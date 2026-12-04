"""Evaluate the best checkpoint on the held-out test split.

Run from ml/ after training:
    python -m training.evaluate

Run this once for the final result. Do not use the test metrics to change hyperparameters, the class
mapping or the checkpoint; use validation.csv for that. The test split is only read here.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from training.config import CLASSES, EVAL_DIR, MIN_TEST_SAMPLES_PER_CLASS, MODEL_DIR, PREPARED_DIR
from training.data import MappedSkinDataset, assert_no_group_leakage, class_counts, get_eval_transform, make_loader
from training.model import build_model
from training.utils import get_device, sha256_file, wilson_interval

LIMITATIONS = [
    "Research prototype. Not a medical device and not a diagnosis. Output must never be shown to users as one.",
    "Trained on HAM10000 only: dermoscopic images from specialist clinics. Performance on ordinary phone photos is unknown and likely worse.",
    "Closed set of 7 classes. The model cannot say 'none of these' and will assign one of the 7 labels to any image, including non-lesions and healthy skin.",
    "Softmax scores are not calibrated probabilities. Do not present them as confidence in a diagnosis without calibration.",
    "No patient identifier in the metadata, so splits are lesion-level. A patient with several lesions can appear in more than one split, which can inflate test scores.",
    "Labels are noisy: only about half are histopathology-confirmed; many nevi are labelled from follow-up imaging.",
    "AKIEC merges actinic keratosis and squamous cell carcinoma (NOS) rows. It is a coarse group, not a single diagnosis.",
    "Strong class imbalance. DF, VASC and AKIEC have few test images, so their metrics have wide confidence intervals.",
    "No evaluation across skin tones, ages, body sites or imaging devices was done, and the dataset is not representative of all skin types.",
    "No out-of-distribution detection, so unusual or poor-quality images are not flagged.",
]


def load_checkpoint(path: Path, device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise RuntimeError(f"Checkpoint classes {ckpt['classes']} differ from config {CLASSES}")
    return ckpt


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs = []
    for i, (x, _) in enumerate(loader, 1):
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        if i % 10 == 0:
            print(f"  predicted {i}/{len(loader)} batches", flush=True)
    probs = np.concatenate(probs)
    return probs.argmax(1), probs


def plot_confusion(cm: np.ndarray, out_path: Path, classes: list[str] = CLASSES) -> None:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, data, title, fmt in (
        (axes[0], cm, "Confusion matrix (counts)", "d"),
        (axes[1], norm, "Row-normalised (share of true class = recall on the diagonal)", ".2f"),
    ):
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=10)
        thresh = data.max() / 2
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_history(history: list[dict], best_epoch: int | None, out_path: Path) -> None:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (cols, title) in zip(
        axes,
        [
            (["train_loss", "val_loss"], "Loss (class-weighted cross-entropy)"),
            (["train_acc", "val_acc"], "Accuracy"),
            (["val_macro_f1"], "Validation macro-F1 (selection metric)"),
        ],
    ):
        for c in cols:
            ax.plot(df["epoch"], df[c], marker="o", markersize=3, label=c)
        ft = df[df["stage"] == "finetune"]
        if len(ft):
            ax.axvline(ft["epoch"].min() - 0.5, color="grey", linestyle=":", label="fine-tuning starts")
        if best_epoch:
            ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.6, label=f"best epoch ({best_epoch})")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set_xlabel("Epoch")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--output-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit-samples", type=int, default=None, help="development only")
    ap.add_argument("--overwrite", action="store_true", help="replace existing evaluation results")
    args = ap.parse_args()

    model_dir, out_dir = args.model_dir, args.output_dir
    ckpt_path = model_dir / "best_model.pt"
    if not ckpt_path.is_file():
        print(f"No checkpoint at {ckpt_path}. Run training.train first.", file=sys.stderr)
        return 1
    if (out_dir / "evaluation_summary.json").exists() and not args.overwrite:
        print(
            f"{out_dir / 'evaluation_summary.json'} exists. The test set should be evaluated once per final model; "
            "use --overwrite to replace it.",
            file=sys.stderr,
        )
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    ckpt = load_checkpoint(ckpt_path, device)
    cfg = ckpt["config"]
    run_info = json.loads((model_dir / "run_info.json").read_text(encoding="utf-8"))
    history = json.loads((model_dir / "history.json").read_text(encoding="utf-8"))

    # ---- leakage and split-consistency checks
    train_csv, val_csv, test_csv = (PREPARED_DIR / f"{s}.csv" for s in ("train", "validation", "test"))
    assert_no_group_leakage({"train": train_csv, "validation": val_csv, "test": test_csv})
    recorded = run_info["dataset"]["split_files_sha256"]
    current = {"train.csv": sha256_file(train_csv), "validation.csv": sha256_file(val_csv)}
    if recorded != current:
        print("ERROR: train/validation CSVs changed since training. The checkpoint no longer matches the splits.", file=sys.stderr)
        return 1
    print("Leakage check passed across train / validation / test. Split files match the training run.")

    # ---- test data
    test_ds = MappedSkinDataset(test_csv, get_eval_transform(cfg["image_size"]), args.limit_samples, cfg["seed"])
    loader = make_loader(test_ds, args.batch_size, False, args.num_workers, cfg["seed"], device.type == "cuda")
    y_true = test_ds.targets
    print(f"Evaluating checkpoint from epoch {ckpt['epoch']} on {len(test_ds)} test images ({device})")

    model = build_model(len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    y_pred, probs = predict(model, loader, device)

    # ---- metrics
    labels = list(range(len(CLASSES)))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    insufficient = []
    for i, c in enumerate(CLASSES):
        ci = wilson_interval(int(cm[i, i]), int(support[i]))
        entry = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "recall_95ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
            "predicted_count": int(cm[:, i].sum()),
        }
        if support[i] < MIN_TEST_SAMPLES_PER_CLASS:
            entry["warning"] = f"Only {int(support[i])} test images (< {MIN_TEST_SAMPLES_PER_CLASS}); metrics are unreliable."
            insufficient.append(c)
        per_class[c] = entry

    report = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0)
    rdf = pd.DataFrame(report).T
    rdf.index.name = "class"
    rdf["recall_95ci_low"] = [per_class[c]["recall_95ci"][0] if c in per_class and per_class[c]["recall_95ci"] else np.nan for c in rdf.index]
    rdf["recall_95ci_high"] = [per_class[c]["recall_95ci"][1] if c in per_class and per_class[c]["recall_95ci"] else np.nan for c in rdf.index]
    rdf["insufficient_test_samples"] = [c in insufficient for c in rdf.index]
    rdf.to_csv(out_dir / "classification_report.csv")

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {"path": str(ckpt_path), "sha256": sha256_file(ckpt_path), "epoch": ckpt["epoch"], "val_metrics_at_selection": ckpt["val_metrics"]},
        "test_set": {
            "images": len(test_ds),
            "unique_lesions": int(test_ds.df["lesion_id"].nunique()),
            "class_counts": class_counts(y_true),
            "csv_sha256": sha256_file(test_csv),
            "limit_samples": args.limit_samples,
        },
        "overall": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_precision": float(macro[0]),
            "macro_recall": float(macro[1]),
            "macro_f1": float(macro[2]),
            "weighted_precision": float(weighted[0]),
            "weighted_recall": float(weighted[1]),
            "weighted_f1": float(weighted[2]),
        },
        "per_class": per_class,
        "classes_with_insufficient_test_samples": insufficient,
        "confusion_matrix": {"labels": CLASSES, "rows_true_cols_predicted": cm.tolist()},
        "reproducibility": {
            "seed": cfg["seed"],
            "training_config": cfg,
            "training_duration_seconds": run_info["training_duration_seconds"],
            "epochs_run": run_info["epochs_run"],
            "versions": run_info["versions"],
            "dataset_images": run_info["dataset"]["images"],
            "dataset_unique_lesions": run_info["dataset"]["unique_lesions"],
            "split_source": run_info["dataset"]["split_source"],
            "patient_level_grouping": run_info["dataset"]["patient_level_grouping"],
            "test_images": len(test_ds),
        },
        "limitations": LIMITATIONS,
        "notes": [
            "Test data was not used for training, early stopping, scheduling, checkpoint selection or hyperparameter tuning.",
            *(["DEVELOPMENT RUN on a subset (--limit-samples). These numbers are not meaningful."] if args.limit_samples or run_info["dataset"]["limit_samples"] else []),
        ],
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pred_df = test_ds.df[["image_id", "lesion_id"]].copy()
    pred_df["true"] = [CLASSES[i] for i in y_true]
    pred_df["predicted"] = [CLASSES[i] for i in y_pred]
    for i, c in enumerate(CLASSES):
        pred_df[f"p_{c}"] = probs[:, i].round(4)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    plot_confusion(cm, out_dir / "confusion_matrix.png")
    plot_history(history, run_info["best_checkpoint"]["epoch"] if run_info["best_checkpoint"] else None, out_dir / "training_history.png")

    # ---- console report
    o = summary["overall"]
    print("\nTest results")
    print(f"  accuracy {o['accuracy']:.3f}   balanced accuracy {o['balanced_accuracy']:.3f}")
    print(f"  macro    P {o['macro_precision']:.3f}  R {o['macro_recall']:.3f}  F1 {o['macro_f1']:.3f}")
    print(f"  weighted P {o['weighted_precision']:.3f}  R {o['weighted_recall']:.3f}  F1 {o['weighted_f1']:.3f}")
    print(f"\n  {'class':<7}{'precision':>10}{'recall':>8}{'F1':>7}{'n':>6}   recall 95% CI")
    for c, e in per_class.items():
        ci = e["recall_95ci"]
        print(f"  {c:<7}{e['precision']:>10.3f}{e['recall']:>8.3f}{e['f1']:>7.3f}{e['support']:>6}   [{ci[0]:.2f}, {ci[1]:.2f}]" + ("  <-- few samples" if c in insufficient else ""))
    if insufficient:
        print(f"\nWARNING: insufficient test samples (< {MIN_TEST_SAMPLES_PER_CLASS}) for: {', '.join(insufficient)}")
    print(f"\nResults written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
