"""Inspect the HAM10000 skin dataset and create leakage-safe train/validation/test splits.

Run from the ml/ folder:
    python -m preprocessing.prepare_skin_dataset

Original images are only read, never modified. Rows with a missing label or an unreadable image are
excluded from the splits and reported; labels are never guessed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

SEED = 42
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
# 20 folds -> 3 for test (15%), 3 for validation (15%), 14 for training (70%).
N_FOLDS, N_TEST_FOLDS, N_VAL_FOLDS = 20, 3, 3
MIN_RECOMMENDED_PER_CLASS_IN_EVAL = 20

ML_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ML_DIR / "datasets" / "skin"


# ----------------------------------------------------------------------------- loading metadata
def load_metadata(csv_path: Path, notes: list[str]) -> pd.DataFrame:
    """Return a table with standard columns: image_id, lesion_id, label, label_source, age, sex, site.

    Supports two layouts: the ISIC-archive export (isic_id, diagnosis_1/2/3) and the original
    Harvard Dataverse file (image_id, dx).
    """
    raw = pd.read_csv(csv_path)
    cols = set(raw.columns)

    if {"isic_id", "diagnosis_3"} <= cols:
        layout = "ISIC archive export (isic_id, diagnosis_1/2/3)"
        label = raw["diagnosis_3"].copy()
        source = pd.Series(np.where(label.notna(), "diagnosis_3", None), index=raw.index, dtype=object)
        # Where the finest label is blank, fall back to the next level that exists in the file.
        # This is a documented metadata field, not an invented label.
        fallback = label.isna() & raw["diagnosis_2"].notna()
        label = label.where(~fallback, raw["diagnosis_2"])
        source = source.where(~fallback, "diagnosis_2")
        std = pd.DataFrame(
            {
                "image_id": raw["isic_id"],
                "lesion_id": raw.get("lesion_id"),
                "label": label,
                "label_source": source,
                "age": raw.get("age_approx"),
                "sex": raw.get("sex"),
                "site": raw.get("anatom_site_1"),
            }
        )
        n_fb = int(fallback.sum())
        if n_fb:
            fb_labels = ", ".join(f"{k} ({v})" for k, v in Counter(raw.loc[fallback, "diagnosis_2"]).items())
            notes.append(f"{n_fb} rows have no diagnosis_3, so diagnosis_2 is used as their label: {fb_labels}.")
    elif {"image_id", "dx"} <= cols:
        layout = "Original HAM10000 file (image_id, dx)"
        std = pd.DataFrame(
            {
                "image_id": raw["image_id"],
                "lesion_id": raw.get("lesion_id"),
                "label": raw["dx"],
                "label_source": np.where(raw["dx"].notna(), "dx", None),
                "age": raw.get("age"),
                "sex": raw.get("sex"),
                "site": raw.get("localization"),
            }
        )
    else:
        raise SystemExit(
            f"Unrecognised metadata columns: {sorted(cols)}. Expected (isic_id, diagnosis_3) or (image_id, dx)."
        )

    std.attrs["layout"] = layout
    return std


# ----------------------------------------------------------------------------- checking images
def find_image(images_dir: Path, image_id: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        p = images_dir / f"{image_id}{ext}"
        if p.is_file():
            return p
    return None


def check_image(path: Path | None) -> dict:
    if path is None:
        return {"status": "missing", "width": None, "height": None, "path": None}
    try:
        with Image.open(path) as im:
            im.verify()  # structural check
        with Image.open(path) as im:
            im.load()  # full decode catches truncated files
            w, h = im.size
        return {"status": "ok", "width": w, "height": h, "path": path}
    except Exception as exc:  # noqa: BLE001 - any failure to decode means the file is unusable
        return {"status": f"corrupted ({type(exc).__name__})", "width": None, "height": None, "path": path}


def check_all_images(df: pd.DataFrame, images_dir: Path, workers: int = 8) -> pd.DataFrame:
    paths = [find_image(images_dir, i) for i in df["image_id"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_image, paths))
    out = df.copy()
    out["status"] = [r["status"] for r in results]
    out["width"] = [r["width"] for r in results]
    out["height"] = [r["height"] for r in results]
    out["image_path"] = [
        r["path"].relative_to(images_dir.parent).as_posix() if r["path"] is not None else None for r in results
    ]
    return out


# ----------------------------------------------------------------------------- splitting
def make_splits(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Assign split names. Rows sharing a lesion_id always land in the same split."""
    # Rows with no lesion_id get their own group (cannot be linked to anything else).
    groups = df["lesion_id"].fillna(df["image_id"]).astype(str).to_numpy()
    y = df["label"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups)):
        fold[idx] = k

    split = np.where(
        fold < N_TEST_FOLDS,
        "test",
        np.where(fold < N_TEST_FOLDS + N_VAL_FOLDS, "validation", "train"),
    )
    out = df.copy()
    out["split"] = split
    out["_group"] = groups
    return out


def assert_no_leakage(df: pd.DataFrame) -> None:
    sets = {s: set(df.loc[df["split"] == s, "_group"]) for s in ("train", "validation", "test")}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise AssertionError(f"Leakage: {len(overlap)} lesion groups appear in both {a} and {b}")
    ids = df["image_id"]
    if ids.duplicated().any():
        raise AssertionError("An image appears more than once across splits")


# ----------------------------------------------------------------------------- reporting
def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "n/a"


def plot_distribution(overall: pd.Series, per_split: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    classes = list(overall.index)

    bars = axes[0].bar(range(len(classes)), overall.values, color="#0AA5B5")
    axes[0].set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    axes[0].set_ylabel("Images")
    axes[0].set_title("Class distribution (usable images)")
    for b, v in zip(bars, overall.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=8)

    width = 0.27
    colors = {"train": "#12306B", "validation": "#0AA5B5", "test": "#9AD8DF"}
    pcts = per_split.div(per_split.sum(axis=0), axis=1) * 100
    for i, s in enumerate(["train", "validation", "test"]):
        axes[1].bar(np.arange(len(classes)) + (i - 1) * width, pcts.loc[classes, s], width, label=s, color=colors[s])
    axes[1].set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    axes[1].set_ylabel("% of split")
    axes[1].set_title("Class share per split")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="folder with images/ and HAM10000_metadata.csv")
    ap.add_argument("--output-dir", type=Path, default=None, help="default: <data-dir>/prepared")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    data_dir: Path = args.data_dir
    images_dir = data_dir / "images"
    csv_path = data_dir / "HAM10000_metadata.csv"
    out_dir: Path = args.output_dir or data_dir / "prepared"

    if not csv_path.is_file():
        print(f"Metadata file not found: {csv_path}", file=sys.stderr)
        return 1
    if not images_dir.is_dir():
        print(f"Images folder not found: {images_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    issues: list[str] = []
    summary: list[tuple[str, str, object]] = []  # (section, metric, value)

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    # ---- metadata
    raw_meta = pd.read_csv(csv_path)
    meta = load_metadata(csv_path, issues)
    n_rows = len(meta)
    say("DermaCare AI - skin dataset report")
    say("=" * 60)
    say(f"Metadata layout : {meta.attrs['layout']}")
    say(f"Metadata rows   : {n_rows}")
    summary += [("dataset", "metadata_layout", meta.attrs["layout"]), ("dataset", "metadata_rows", n_rows)]

    # ---- missing metadata values (per original column)
    say("\nMissing metadata values (raw file)")
    missing = raw_meta.isna().sum()
    for col, n in missing.items():
        if n:
            say(f"  {col:<26}{n:>7}  ({pct(int(n), n_rows)})")
        summary.append(("missing_values", col, int(n)))
    if not missing.any():
        say("  none")

    # ---- duplicate identifiers
    dup_mask = meta["image_id"].duplicated(keep=False)
    n_dup_rows = int(dup_mask.sum())
    n_dup_ids = int(meta.loc[dup_mask, "image_id"].nunique())
    say(f"\nDuplicate image identifiers: {n_dup_ids} ids across {n_dup_rows} rows")
    summary.append(("integrity", "duplicate_image_ids", n_dup_ids))
    if n_dup_ids:
        issues.append(f"{n_dup_ids} image ids are duplicated in the metadata; only the first row of each is kept.")
        meta = meta.drop_duplicates("image_id", keep="first").reset_index(drop=True)

    # ---- images on disk
    say(f"\nChecking {len(meta)} images (decoding every file, this can take a minute)...")
    checked = check_all_images(meta, images_dir, args.workers)
    n_ok = int((checked["status"] == "ok").sum())
    n_missing = int((checked["status"] == "missing").sum())
    n_corrupt = int(checked["status"].str.startswith("corrupted").sum())
    say(f"  readable : {n_ok}")
    say(f"  missing  : {n_missing}")
    say(f"  corrupted: {n_corrupt}")
    summary += [
        ("images", "referenced", len(checked)),
        ("images", "readable", n_ok),
        ("images", "missing", n_missing),
        ("images", "corrupted", n_corrupt),
    ]
    problems = checked[checked["status"] != "ok"][["image_id", "status"]]
    if len(problems):
        problems.to_csv(out_dir / "problem_images.csv", index=False)
        issues.append(f"{len(problems)} referenced images are missing or corrupted (see problem_images.csv); excluded.")

    referenced = set(checked["image_id"])
    on_disk = {p.stem for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    unreferenced = sorted(on_disk - referenced)
    say(f"  image files not listed in metadata: {len(unreferenced)}")
    summary.append(("images", "files_not_in_metadata", len(unreferenced)))
    if unreferenced:
        issues.append(f"{len(unreferenced)} image files on disk are not in the metadata and are ignored.")

    ok = checked[checked["status"] == "ok"]
    sizes = Counter(zip(ok["width"].astype(int), ok["height"].astype(int)))
    say("  most common image sizes (w x h): " + ", ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.most_common(3)))
    small = int(((ok["width"] < 224) | (ok["height"] < 224)).sum())
    summary.append(("images", "smaller_than_224px", small))
    if small:
        issues.append(f"{small} images are smaller than 224 px on a side and would be upscaled.")

    # ---- labels
    say("\nClass distribution (all metadata rows)")
    n_no_label = int(checked["label"].isna().sum())
    all_counts = checked["label"].value_counts()
    for cls, n in all_counts.items():
        say(f"  {cls:<34}{n:>7}  ({pct(int(n), len(checked))})")
        summary.append(("class_all_rows", cls, int(n)))
    say(f"  {'(no label)':<34}{n_no_label:>7}")
    summary.append(("class_all_rows", "(no label)", n_no_label))
    if n_no_label:
        issues.append(f"{n_no_label} rows have no label and are excluded (labels are not guessed).")

    usable = checked[(checked["status"] == "ok") & checked["label"].notna()].reset_index(drop=True)
    say(f"\nUsable images (readable and labelled): {len(usable)}")
    summary.append(("dataset", "usable_images", len(usable)))

    counts = usable["label"].value_counts()
    ratio = counts.max() / counts.min()
    say(f"Imbalance (largest / smallest class): {ratio:.1f}x   [{counts.idxmax()} vs {counts.idxmin()}]")
    summary.append(("dataset", "imbalance_ratio", round(float(ratio), 2)))
    if ratio > 10:
        issues.append(
            f"Strong class imbalance ({ratio:.0f}x between '{counts.idxmax()}' and '{counts.idxmin()}'). "
            "Use class weights or balanced sampling, and report per-class metrics, not just accuracy."
        )

    # ---- grouping
    has_lesion = usable["lesion_id"].notna()
    n_lesions = int(usable.loc[has_lesion, "lesion_id"].nunique())
    multi = usable[has_lesion].groupby("lesion_id").size()
    n_multi = int((multi > 1).sum())
    say(f"\nLesions: {n_lesions} unique lesion_ids; {n_multi} lesions have more than one image")
    summary += [("grouping", "unique_lesion_ids", n_lesions), ("grouping", "lesions_with_multiple_images", n_multi)]
    if (~has_lesion).any():
        issues.append(f"{int((~has_lesion).sum())} usable rows have no lesion_id; each is treated as its own group.")
    conflict = usable[has_lesion].groupby("lesion_id")["label"].nunique()
    n_conflict = int((conflict > 1).sum())
    summary.append(("grouping", "lesions_with_conflicting_labels", n_conflict))
    if n_conflict:
        issues.append(f"{n_conflict} lesion_ids carry more than one label across their images. They are kept together in one split.")
    if "patient_id" not in raw_meta.columns:
        issues.append(
            "There is no patient identifier. Splits are grouped by lesion_id, so two different lesions from "
            "the same patient can still fall in different splits. Reported accuracy may be slightly optimistic."
        )

    # ---- split
    say(f"\nSplitting with seed {args.seed}: grouped by lesion_id, stratified by label")
    split_df = make_splits(usable, args.seed)
    assert_no_leakage(split_df)
    say("  leakage check passed: no lesion appears in more than one split")

    order = ["train", "validation", "test"]
    per_split = split_df.pivot_table(index="label", columns="split", values="image_id", aggfunc="count", fill_value=0)
    per_split = per_split.reindex(columns=order, fill_value=0).loc[counts.index]
    totals = per_split.sum()
    header = f"  {'class':<34}" + "".join(f"{s:>16}" for s in order)
    say(header)
    for cls, row in per_split.iterrows():
        say(f"  {cls:<34}" + "".join(f"{int(row[s]):>9} ({100 * row[s] / counts[cls]:>4.1f}%)" for s in order))
    say(f"  {'TOTAL':<34}" + "".join(f"{int(totals[s]):>9} ({100 * totals[s] / len(split_df):>4.1f}%)" for s in order))
    for s in order:
        summary.append(("split_total", s, int(totals[s])))
        for cls in per_split.index:
            summary.append((f"split_{s}", cls, int(per_split.loc[cls, s])))

    thin = [(c, s) for c in per_split.index for s in ("validation", "test") if per_split.loc[c, s] < MIN_RECOMMENDED_PER_CLASS_IN_EVAL]
    for c, s in thin:
        issues.append(f"Class '{c}' has only {int(per_split.loc[c, s])} images in {s}; metrics for it will be noisy.")

    # ---- how labels were confirmed (ISIC export only)
    if "diagnosis_confirm_type" in raw_meta.columns:
        confirm = raw_meta["diagnosis_confirm_type"].value_counts(dropna=False)
        say("\nHow diagnoses were confirmed (raw file)")
        for k, v in confirm.items():
            say(f"  {str(k):<48}{v:>7}  ({pct(int(v), n_rows)})")
            summary.append(("confirm_type", str(k), int(v)))
        non_histo = int(n_rows - confirm.get("histopathology", 0))
        if non_histo:
            issues.append(
                f"Only {pct(int(confirm.get('histopathology', 0)), n_rows)} of labels are histopathology-confirmed; "
                f"{non_histo} rest on follow-up imaging, expert consensus or confocal microscopy, so some labels are noisy."
            )

    # ---- dataset-level caveats
    if "image_type" in raw_meta.columns:
        types = raw_meta["image_type"].value_counts(dropna=False).to_dict()
        say(f"\nImage types in metadata: {types}")
    issues.append(
        "HAM10000 contains dermoscopic images from clinics. A model trained on it may not transfer to "
        "ordinary phone photos, and it covers only 7-8 lesion types; it is not a general skin-condition dataset."
    )

    # ---- write outputs
    cols = ["image_id", "lesion_id", "label", "label_source", "image_path", "age", "sex", "site", "width", "height"]
    for s, fname in (("train", "train.csv"), ("validation", "validation.csv"), ("test", "test.csv")):
        split_df.loc[split_df["split"] == s, cols].sort_values("image_id").to_csv(out_dir / fname, index=False)

    classes = sorted(counts.index)
    (out_dir / "label_map.json").write_text(json.dumps({c: i for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    pd.DataFrame(summary, columns=["section", "metric", "value"]).to_csv(out_dir / "dataset_summary.csv", index=False)
    plot_distribution(counts, per_split, out_dir / "class_distribution.png")

    say("\nData quality issues and caveats")
    for i, msg in enumerate(issues, 1):
        say(f"  {i}. {msg}")
    (out_dir / "dataset_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    say(f"\nOutputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
