"""Inspect SCIN for hair/scalp content and, only if the data is sufficient, create train/validation/test splits.

Run from the ml/ folder:
    python -m preprocessing.prepare_hair_dataset

SCIN (https://github.com/google-research-datasets/scin) is a general dermatology dataset. It has NO scalp or
hair-location field, so nothing is assumed to be hair-related. A case counts as hair-relevant only when
it has (a) a hair-specific dermatologist diagnosis or (b) a self-reported hair category. Everything else is
excluded and counted. If the supported categories do not reach the minimum size, no splits are written and
the report says so. Nothing is oversampled, augmented or synthesised here.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from preprocessing.prepare_skin_dataset import assert_no_leakage, make_splits  # noqa: E402  (reuse leakage-safe splitter)
from training.hair_config import (  # noqa: E402
    HAIR_DATA_DIR,
    HAIR_EVAL_DIR,
    HAIR_PREPARED_DIR,
    MIN_CASES_PER_CLASS,
    MIN_CLASSES,
)

SEED = 42
SCIN_BASE = "https://storage.googleapis.com/dx-scin-public-data/"
META_FILES = {"scin_cases.csv": "dataset/scin_cases.csv", "scin_labels.csv": "dataset/scin_labels.csv"}
IMAGE_COLS = ["image_1_path", "image_2_path", "image_3_path"]
SHOT_COLS = ["image_1_shot_type", "image_2_shot_type", "image_3_shot_type"]
GRADABLE_COLS = [f"dermatologist_gradable_for_skin_condition_{i}" for i in (1, 2, 3)]

# A dermatologist diagnosis must carry at least this share of SCIN's weighted label to define a case's category.
DOMINANT_WEIGHT = 0.5

# ----------------------------------------------------------------------------------------------------------------
# Category definitions. Every rule is based on the annotations that actually exist in SCIN.
# ----------------------------------------------------------------------------------------------------------------
# Dermatologist diagnoses that are specific to hair or hair follicles. Generic conditions that can occur on the
# scalp but also anywhere else (psoriasis, seborrheic dermatitis, tinea, eczema, folliculitis) are NOT listed
# because SCIN does not record whether they are on the scalp.
DERM_CATEGORIES: dict[str, list[str]] = {
    "ALOPECIA": ["Traction alopecia", "Frontal fibrosing alopecia"],  # plus any name containing "alopecia"
    "HAIR_FOLLICLE_DISORDER": [
        "Folliculitis decalvans",
        "Acne keloidalis",
        "Perifolliculitis",
        "Agminate folliculitis",
        "Ingrown hair",
    ],
    "LICE_INFESTATION": ["Dermatosis caused by lice"],
}
# Self-reported by the contributor (not a clinician's diagnosis). Used only when there is no hair-specific diagnosis.
SELF_REPORTED = {"HAIR_LOSS": "SELF_REPORTED_HAIR_LOSS"}
# Hair-related but too heterogeneous to be one class.
SELF_REPORTED_AMBIGUOUS = {"OTHER_HAIR_PROBLEM"}
# Generic diagnoses that cannot be tied to the scalp. Reported for transparency, never used as classes.
SITE_AMBIGUOUS = ["Seborrheic Dermatitis", "Psoriasis", "Tinea", "Folliculitis", "Eczema"]


def derm_category(condition: str) -> str | None:
    if "alopecia" in condition.lower():
        return "ALOPECIA"
    for cat, names in DERM_CATEGORIES.items():
        if condition in names:
            return cat
    return None


# ----------------------------------------------------------------------------------------------------------------
def download(url: str, dest: Path, timeout: int = 60) -> str:
    """Download a public file. Returns 'ok', 'exists' or 'missing' (HTTP 404)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:
            f.write(r.read())
        return "ok"
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "missing"
        raise


def load_scin(raw_dir: Path) -> pd.DataFrame:
    for name, rel in META_FILES.items():
        if download(SCIN_BASE + rel, raw_dir / name) == "missing":
            raise SystemExit(f"{name} not found at {SCIN_BASE + rel}")
    cases = pd.read_csv(raw_dir / "scin_cases.csv", dtype={"case_id": str})
    labels = pd.read_csv(raw_dir / "scin_labels.csv", dtype={"case_id": str})
    df = cases.merge(labels, on="case_id", validate="one_to_one")
    df["conds"] = df["dermatologist_skin_condition_on_label_name"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) else []
    )
    df["weighted"] = df["weighted_skin_condition_label"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) else {}
    )
    return df


def assign_category(row) -> tuple[str | None, str]:
    """Return (category or None, reason). `reason` explains every exclusion."""
    # Hair-specific dermatologist diagnoses, using SCIN's own weighted label.
    cats = {}
    any_listed = set()
    for cond, w in row["weighted"].items():
        c = derm_category(cond)
        if c:
            any_listed.add(c)
            if w >= DOMINANT_WEIGHT:
                cats[c] = max(cats.get(c, 0), w)
    if len(cats) == 1:
        return next(iter(cats)), "dermatologist diagnosis (dominant)"
    if len(cats) > 1:
        return None, "excluded: conflicting hair categories"
    if any_listed:
        return None, "excluded: hair-specific diagnosis only a minor differential"

    sr = row["related_category"]
    if sr in SELF_REPORTED:
        return SELF_REPORTED[sr], "self-reported category (no dermatologist hair diagnosis)"
    if sr in SELF_REPORTED_AMBIGUOUS:
        return None, "excluded: self-reported 'other hair problem' is too heterogeneous"
    return None, "not hair-relevant"


# ----------------------------------------------------------------------------------------------------------------
def image_quality(path: Path) -> dict:
    """Decode the file and compute simple technical measures. This is not a clinical quality judgement."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            g = im.convert("L")
            g.thumbnail((512, 512))
            a = np.asarray(g, dtype=np.float64)
        lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
        return {
            "readable": True,
            "width": w,
            "height": h,
            "blur_score": round(float(lap.var()), 1),  # variance of Laplacian; low = blurry
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    except Exception:  # noqa: BLE001
        return {"readable": False, "width": None, "height": None, "blur_score": None, "sha256": None}


def write_splits(included: pd.DataFrame, supported: list[str], seed: int, out_dir: Path) -> dict[str, int]:
    """Write grouped, stratified train/validation/test CSVs for the supported categories only.

    `included` has one row per usable image with columns case_id, category, image_file, image_path,
    shot_type, width, height. All images of a case stay in one split. Nothing is oversampled.
    """
    use = included[included["category"].isin(supported)].copy()
    use = use.rename(columns={"case_id": "lesion_id", "category": "label"})
    use["image_id"] = use["image_file"]
    split_df = make_splits(use.reset_index(drop=True), seed)
    assert_no_leakage(split_df)
    cols = ["image_id", "lesion_id", "label", "image_path", "shot_type", "width", "height"]
    for s in ("train", "validation", "test"):
        split_df.loc[split_df["split"] == s, cols].to_csv(out_dir / f"{s}.csv", index=False)
    (out_dir / "label_map.json").write_text(json.dumps({c: i for i, c in enumerate(sorted(supported))}, indent=2), encoding="utf-8")
    return {k: int(v) for k, v in split_df["split"].value_counts().items()}


def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=HAIR_DATA_DIR)
    ap.add_argument("--output-dir", type=Path, default=HAIR_PREPARED_DIR)
    ap.add_argument("--report-dir", type=Path, default=HAIR_EVAL_DIR, help="copy of the feasibility report")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-cases-per-class", type=int, default=MIN_CASES_PER_CLASS)
    ap.add_argument("--min-classes", type=int, default=MIN_CLASSES)
    args = ap.parse_args()
    if args.min_cases_per_class < 20:
        ap.error("--min-cases-per-class must be at least 20 (the 20-fold grouped splitter needs that many cases per class)")

    data_dir, out_dir = args.data_dir, args.output_dir
    images_dir = data_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    summary: list[tuple[str, str, object]] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    df = load_scin(data_dir / "scin_raw")
    n = len(df)
    say("DermaCare AI - hair/scalp dataset feasibility report (source: SCIN)")
    say("=" * 70)
    say(f"SCIN cases: {n}   images: {int(df[IMAGE_COLS].notna().sum().sum())}")

    # ---- what annotations exist
    say("\n1. Relevant annotations that exist in SCIN")
    has_label = df["conds"].str.len() > 0
    say(f"  cases with a dermatologist condition label : {int(has_label.sum())} ({pct(int(has_label.sum()), n)})")
    say(f"  cases with no dermatologist label           : {int((~has_label).sum())} (ungradable or no condition assigned)")
    say(f"  body-part field: only 'head_or_neck' ({int((df.body_parts_head_or_neck == 'YES').sum())} cases). "
        "There is NO scalp or hair-region field.")
    rc = df["related_category"].fillna("(missing)").value_counts()
    say("  self-reported related_category: " + ", ".join(f"{k} {v}" for k, v in rc.items()))
    summary += [("annotations", "cases", n), ("annotations", "cases_with_derm_label", int(has_label.sum()))]
    summary += [("related_category", str(k), int(v)) for k, v in rc.items()]

    # ---- site-ambiguous generic diagnoses
    say("\n2. Generic diagnoses that can occur on the scalp but are NOT used (site unknown)")
    head = df["body_parts_head_or_neck"] == "YES"
    for name in SITE_AMBIGUOUS:
        listed = df["conds"].apply(lambda cs, nm=name: nm in cs)
        say(f"  {name:<24} any site {int(listed.sum()):>4}   marked head_or_neck {int((listed & head).sum()):>3}")
        summary += [("site_ambiguous_any_site", name, int(listed.sum())), ("site_ambiguous_head_or_neck", name, int((listed & head).sum()))]
    say("  head_or_neck is dominated by face conditions (e.g. contact dermatitis, acne, rosacea), so these cases")
    say("  cannot be treated as scalp. They are excluded rather than guessed.")

    # ---- assign categories
    res = df.apply(assign_category, axis=1, result_type="expand")
    df["category"], df["reason"] = res[0], res[1]
    hair_annot = df["reason"] != "not hair-relevant"
    say(f"\n3. Cases with any hair-specific annotation: {int(hair_annot.sum())} of {n}")
    say("  Reason breakdown (hair-relevant only):")
    for reason, k in df.loc[hair_annot, "reason"].value_counts().items():
        say(f"    {reason:<75}{k:>4}")
        summary.append(("case_reason", reason, int(k)))

    # ---- per-case image listing
    rows = []
    for _, r in df[hair_annot].iterrows():
        for col, shot in zip(IMAGE_COLS, SHOT_COLS):
            if isinstance(r[col], str):
                rows.append(
                    {
                        "case_id": r["case_id"],
                        "category": r["category"],
                        "reason": r["reason"],
                        "image_remote_path": r[col],
                        "image_file": Path(r[col]).name,
                        "shot_type": r[shot],
                        "body_part_head_or_neck": r["body_parts_head_or_neck"] == "YES",
                        "derm_conditions": "; ".join(r["conds"]),
                        "derm_label_available": len(r["conds"]) > 0,
                        "gradable_ratings": "|".join(str(r[c]) for c in GRADABLE_COLS if pd.notna(r[c])),
                        "fitzpatrick_skin_type": r["fitzpatrick_skin_type"],
                    }
                )
    cand = pd.DataFrame(rows)

    # ---- download only the images of hair-annotated cases and check them
    say(f"\n4. Image inspection ({len(cand)} images of hair-annotated cases; other SCIN images are not downloaded)")
    status = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        status = list(pool.map(lambda p: download(SCIN_BASE + p, images_dir / Path(p).name), cand["image_remote_path"]))
    cand["download"] = status
    qual = [image_quality(images_dir / f) if s != "missing" else {"readable": False, "width": None, "height": None, "blur_score": None, "sha256": None}
            for f, s in zip(cand["image_file"], status)]
    cand = pd.concat([cand, pd.DataFrame(qual)], axis=1)
    cand["image_path"] = "images/" + cand["image_file"]
    n_ok = int(cand["readable"].sum())
    say(f"  readable {n_ok}, missing/unreadable {len(cand) - n_ok}")
    if n_ok:
        ok = cand[cand["readable"]]
        say(f"  size range: min side {int(ok[['width', 'height']].min().min())} px, median {int(ok[['width', 'height']].median().median())} px")
        say(f"  blur score (variance of Laplacian) median {ok['blur_score'].median():.0f}; lowest 10%: {ok['blur_score'].quantile(0.1):.0f}")
        dup = int(ok["sha256"].duplicated(keep=False).sum())
        say(f"  images with byte-identical duplicates inside this set: {dup}")
    say("  shot types: " + ", ".join(f"{k} {v}" for k, v in cand["shot_type"].fillna("NA").value_counts().items()))
    no_label = cand.drop_duplicates("case_id")
    say(f"  cases with no dermatologist label (so no dermatologist quality rating): "
        f"{int((~no_label['derm_label_available']).sum())} of {len(no_label)}")

    # ---- class sizes and feasibility
    included = cand[(cand["category"].notna()) & cand["readable"]]
    per_class = included.groupby("category").agg(cases=("case_id", "nunique"), images=("image_file", "count"))
    say(f"\n5. Supported categories and their sizes (minimum {args.min_cases_per_class} independent cases per class)")
    say(f"  {'category':<28}{'cases':>7}{'images':>8}   verdict")
    all_cats = list(DERM_CATEGORIES) + list(SELF_REPORTED.values())
    supported = []
    for cat in all_cats:
        c = int(per_class.loc[cat, "cases"]) if cat in per_class.index else 0
        i = int(per_class.loc[cat, "images"]) if cat in per_class.index else 0
        ok_cat = c >= args.min_cases_per_class
        if ok_cat:
            supported.append(cat)
        say(f"  {cat:<28}{c:>7}{i:>8}   {'OK' if ok_cat else f'INSUFFICIENT (needs {args.min_cases_per_class})'}")
        summary += [("category_cases", cat, c), ("category_images", cat, i)]

    feasible = len(supported) >= args.min_classes
    say(f"\n  Classes meeting the minimum: {len(supported)} (need at least {args.min_classes})")
    say(f"  VERDICT: {'SUFFICIENT - splits created' if feasible else 'INSUFFICIENT - no splits and no model will be produced'}")
    summary.append(("feasibility", "feasible", feasible))

    # ---- limitations that apply regardless
    issues = [
        "SCIN has no scalp/hair location field; 'head_or_neck' mostly contains facial conditions.",
        "SCIN has no contributor/patient identifier. Images are grouped by case_id (one submission), so one person "
        "who submitted several cases could appear in several splits.",
        "Dermatologist labels exist for only part of the cases; many hair-annotated cases have no dermatologist label, "
        "so their category rests on the contributor's own description.",
        "Photos are crowdsourced phone images with varied lighting and framing, and SCIN skews to short-duration, "
        "inflammatory or infectious conditions. Chronic hair-loss conditions are almost absent.",
        "Common hair/scalp conditions (androgenetic alopecia, alopecia areata, telogen effluvium, dandruff, scalp "
        "psoriasis, tinea capitis) are not present as labelled categories.",
    ]
    if not feasible:
        issues.append(
            "The supported categories are far below the minimum. Training on them would give metrics that are "
            "statistical noise, so no model is trained."
        )
    say("\n6. Limitations and issues")
    for i, m in enumerate(issues, 1):
        say(f"  {i}. {m}")

    # ---- outputs
    cand.drop(columns=["sha256"]).to_csv(out_dir / "candidate_manifest.csv", index=False)
    pd.DataFrame(summary, columns=["section", "metric", "value"]).to_csv(out_dir / "dataset_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    cases = [int(per_class.loc[c, "cases"]) if c in per_class.index else 0 for c in all_cats]
    bars = ax.bar(range(len(all_cats)), cases, color="#0AA5B5")
    ax.axhline(args.min_cases_per_class, color="#B42318", linestyle="--", label=f"minimum ({args.min_cases_per_class} cases)")
    ax.set_xticks(range(len(all_cats)), all_cats, rotation=25, ha="right")
    ax.set_ylabel("Independent cases (usable images)")
    ax.set_title("SCIN hair/scalp categories vs required size")
    for b, v in zip(bars, cases):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    manifest = {
        "source": "SCIN (Google Research), gs://dx-scin-public-data",
        "feasible": feasible,
        "min_cases_per_class": args.min_cases_per_class,
        "min_classes": args.min_classes,
        "cases_per_category": {c: int(per_class.loc[c, "cases"]) if c in per_class.index else 0 for c in all_cats},
        "supported_categories": supported if feasible else [],
        "images_root": str(data_dir),
        "grouping": "case_id (no patient identifier available)",
        "seed": args.seed,
        "issues": issues,
    }

    if feasible:
        manifest["split_sizes"] = write_splits(included, supported, args.seed, out_dir)
        say(f"\nSplits written (grouped by case_id): {manifest['split_sizes']}")
    else:
        for stale in ("train.csv", "validation.csv", "test.csv", "label_map.json"):
            (out_dir / stale).unlink(missing_ok=True)  # never leave splits from an earlier, different run behind

    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = "\n".join(lines) + "\n"
    (out_dir / "dataset_report.txt").write_text(report, encoding="utf-8")
    (args.report_dir / "dataset_feasibility_report.txt").write_text(report, encoding="utf-8")
    (args.report_dir / "dataset_feasibility.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    say(f"\nOutputs written to {out_dir} and {args.report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
