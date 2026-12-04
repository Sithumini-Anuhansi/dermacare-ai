"""Evaluate the best hair/scalp checkpoint on the held-out test split.

Run from ml/ after training:
    python -m training.hair_evaluate

Run once for the final result. Never use test metrics to change hyperparameters or choose a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from preprocessing.dataset import SkinLesionDataset
from preprocessing.transforms import get_eval_transform
from training.data import assert_no_group_leakage, make_loader
from training.evaluate import plot_confusion, plot_history, predict
from training.hair_config import HAIR_EVAL_DIR, HAIR_MODEL_DIR, HAIR_PREPARED_DIR, MIN_TEST_SAMPLES_PER_CLASS
from training.model import build_mobilenet_v3_small
from training.utils import get_device, sha256_file, wilson_interval

LIMITATIONS = [
    "Research prototype. Not a medical device and not a diagnosis. Output must never be presented as one.",
    "The model only knows the categories in its training data. It cannot detect any hair or scalp condition outside "
    "them, and it will assign one of its categories to any image, including healthy scalp or unrelated photos.",
    "The categories and their size depend entirely on the dataset used; see class_mapping.json and the dataset report.",
    "Splits are grouped by case, not by patient (no patient identifier), so a person with several cases can appear in "
    "more than one split, which can inflate test scores.",
    "Crowdsourced or clinic photos differ from a user's own photos in lighting, framing and hair type. No testing "
    "across skin tones, hair types or devices was done.",
    "Softmax scores are not calibrated probabilities.",
    "Classes with few test cases have very wide confidence intervals; treat their metrics as unreliable.",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=HAIR_MODEL_DIR)
    ap.add_argument("--splits-dir", type=Path, default=HAIR_PREPARED_DIR)
    ap.add_argument("--output-dir", type=Path, default=HAIR_EVAL_DIR)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit-samples", type=int, default=None, help="development only")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ckpt_path = args.model_dir / "best_model.pt"
    if not ckpt_path.is_file():
        print(f"No checkpoint at {ckpt_path}. Train first (python -m training.hair_train).", file=sys.stderr)
        return 1
    out_dir = args.output_dir
    if (out_dir / "evaluation_summary.json").exists() and not args.overwrite:
        print("evaluation_summary.json exists. Evaluate the final model once; use --overwrite to replace.", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    classes = list(ckpt["classes"])
    cfg = ckpt["config"]
    run_info = json.loads((args.model_dir / "run_info.json").read_text(encoding="utf-8"))
    history = json.loads((args.model_dir / "history.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.splits_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

    train_csv, val_csv, test_csv = (args.splits_dir / f"{s}.csv" for s in ("train", "validation", "test"))
    assert_no_group_leakage({"train": train_csv, "validation": val_csv, "test": test_csv})
    recorded = run_info["dataset"]["files_sha256"]
    if recorded != {"train.csv": sha256_file(train_csv), "validation.csv": sha256_file(val_csv)}:
        print("ERROR: train/validation CSVs changed since training.", file=sys.stderr)
        return 1
    print("Leakage check passed across train / validation / test. Split files match the training run.")

    class_to_idx = {c: i for i, c in enumerate(classes)}
    ds = SkinLesionDataset(test_csv, Path(manifest["images_root"]), class_to_idx, get_eval_transform(cfg["image_size"]))
    if args.limit_samples and args.limit_samples < len(ds.df):
        ds.df = ds.df.sample(args.limit_samples, random_state=cfg["seed"]).reset_index(drop=True)
    unknown = sorted(set(ds.df["label"]) - set(classes))
    if unknown:
        print(f"ERROR: test labels not seen by the model: {unknown}", file=sys.stderr)
        return 1
    y_true = ds.df["label"].map(class_to_idx).to_numpy()
    loader = make_loader(ds, args.batch_size, False, args.num_workers, cfg["seed"], device.type == "cuda")
    print(f"Evaluating epoch {ckpt['epoch']} on {len(ds)} test images ({device})")

    model = build_mobilenet_v3_small(len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    y_pred, probs = predict(model, loader, device)

    labels = list(range(len(classes)))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class, insufficient = {}, []
    for i, c in enumerate(classes):
        ci = wilson_interval(int(cm[i, i]), int(support[i]))
        e = {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i]),
             "recall_95ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None, "predicted_count": int(cm[:, i].sum())}
        if support[i] < MIN_TEST_SAMPLES_PER_CLASS:
            e["warning"] = f"Only {int(support[i])} test images (< {MIN_TEST_SAMPLES_PER_CLASS}); metrics are unreliable."
            insufficient.append(c)
        per_class[c] = e

    rdf = pd.DataFrame(classification_report(y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0)).T
    rdf.index.name = "class"
    rdf["insufficient_test_samples"] = [c in insufficient for c in rdf.index]
    rdf.to_csv(out_dir / "classification_report.csv")

    dev = bool(args.limit_samples or run_info["dataset"].get("limit_samples"))
    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "mobilenet_v3_small",
        "checkpoint": {"sha256": sha256_file(ckpt_path), "epoch": ckpt["epoch"], "val_metrics_at_selection": ckpt["val_metrics"]},
        "test_set": {"images": len(ds), "unique_groups": int(ds.df["lesion_id"].nunique()),
                     "class_counts": {c: int((y_true == i).sum()) for i, c in enumerate(classes)}, "csv_sha256": sha256_file(test_csv)},
        "overall": {"accuracy": float(accuracy_score(y_true, y_pred)), "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                    "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
                    "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]), "weighted_f1": float(weighted[2])},
        "per_class": per_class,
        "classes_with_insufficient_test_samples": insufficient,
        "confusion_matrix": {"labels": classes, "rows_true_cols_predicted": cm.tolist()},
        "reproducibility": {"seed": cfg["seed"], "training_config": cfg, "training_duration_seconds": run_info["training_duration_seconds"],
                            "epochs_run": run_info["epochs_run"], "versions": run_info["versions"], "dataset": run_info["dataset"],
                            "dataset_source": manifest.get("source")},
        "limitations": LIMITATIONS,
        "notes": ["Test data was not used for training, early stopping, scheduling, checkpoint selection or tuning.",
                  "No synthetic or oversampled images are in the test split."]
                 + (["DEVELOPMENT RUN on a subset or stand-in data. These numbers are not meaningful."] if dev else []),
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pdf = ds.df[["image_id", "lesion_id"]].copy()
    pdf["true"] = [classes[i] for i in y_true]
    pdf["predicted"] = [classes[i] for i in y_pred]
    for i, c in enumerate(classes):
        pdf[f"p_{c}"] = probs[:, i].round(4)
    pdf.to_csv(out_dir / "test_predictions.csv", index=False)
    plot_confusion(cm, out_dir / "confusion_matrix.png", classes)
    plot_history(history, run_info["best_checkpoint"]["epoch"] if run_info["best_checkpoint"] else None, out_dir / "training_history.png")

    o = summary["overall"]
    print(f"\nTest results: accuracy {o['accuracy']:.3f}, macro P {o['macro_precision']:.3f} R {o['macro_recall']:.3f} "
          f"F1 {o['macro_f1']:.3f}, weighted F1 {o['weighted_f1']:.3f}")
    for c, e in per_class.items():
        print(f"  {c:<28} P {e['precision']:.3f} R {e['recall']:.3f} n={e['support']}" + ("  <-- few samples" if c in insufficient else ""))
    if insufficient:
        print(f"WARNING: insufficient test samples (< {MIN_TEST_SAMPLES_PER_CLASS}) for: {', '.join(insufficient)}")
    print(f"Results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
