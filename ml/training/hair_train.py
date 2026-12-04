"""Train the MobileNetV3-Small hair/scalp classifier (transfer learning).

Run from ml/:
    python -m training.hair_train

The trainer only runs on a dataset that preprocessing.prepare_hair_dataset has certified as sufficient
(`dataset_manifest.json` with "feasible": true). With the current SCIN data it refuses to start, on purpose.
Only train.csv and validation.csv are read. test.csv is never opened here.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

from preprocessing.dataset import SkinLesionDataset
from preprocessing.transforms import get_eval_transform, get_train_transform
from training.config import ML_DIR
from training.data import assert_no_group_leakage, compute_class_weights, make_loader
from training.hair_config import HAIR_MODEL_DIR, HAIR_PREPARED_DIR, HairTrainConfig
from training.model import (
    build_mobilenet_v3_small,
    count_parameters,
    freeze_backbone,
    unfreeze_last_blocks,
)
from training.train import MIN_DELTA, run_epoch
from training.utils import get_device, git_commit, set_seed, sha256_file


def load_certified_splits(splits_dir: Path) -> tuple[dict, dict[str, int]]:
    """Return (manifest, class_to_index) or exit with a clear message if the dataset is not usable."""
    manifest_path = splits_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"{manifest_path} not found. Run `python -m preprocessing.prepare_hair_dataset` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("feasible"):
        counts = manifest.get("cases_per_category", {})
        raise SystemExit(
            "Training refused: the dataset is not sufficient for reliable classification.\n"
            f"  Cases per category: {counts}\n"
            f"  Required: at least {manifest.get('min_cases_per_class')} cases in each of "
            f"{manifest.get('min_classes')}+ categories.\n"
            "  See ml/evaluation/hair/dataset_feasibility_report.txt. A larger, suitably labelled dataset is needed."
        )
    for name in ("train.csv", "validation.csv", "label_map.json"):
        if not (splits_dir / name).is_file():
            raise SystemExit(f"{splits_dir / name} is missing. Re-run the dataset preparation.")
    return manifest, json.loads((splits_dir / "label_map.json").read_text(encoding="utf-8"))


def parse_args() -> tuple[HairTrainConfig, argparse.Namespace]:
    d = HairTrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(HairTrainConfig):
        if f.name in ("pretrained", "architecture"):
            continue
        default = getattr(d, f.name)
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=int if f.name == "limit_samples" else type(default), default=default)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline code tests only)")
    ap.add_argument("--splits-dir", type=Path, default=HAIR_PREPARED_DIR)
    ap.add_argument("--output-dir", type=Path, default=HAIR_MODEL_DIR)
    ap.add_argument("--overwrite", action="store_true")
    ns = ap.parse_args()
    cfg = HairTrainConfig(**{f.name: getattr(ns, f.name) for f in fields(HairTrainConfig) if f.name not in ("pretrained", "architecture")})
    cfg.pretrained = not ns.no_pretrained
    return cfg, ns


def make_dataset(csv: Path, images_root: Path, class_to_idx: dict[str, int], transform, limit: int | None, seed: int):
    ds = SkinLesionDataset(csv, images_root, class_to_idx, transform)
    unknown = sorted(set(ds.df["label"]) - set(class_to_idx))
    if unknown:
        raise SystemExit(f"{csv.name} has labels that are not in label_map.json: {unknown}")
    if limit is not None and limit < len(ds.df):
        ds.df = ds.df.sample(limit, random_state=seed).reset_index(drop=True)
    return ds


def main() -> int:
    cfg, ns = parse_args()
    out_dir: Path = ns.output_dir
    manifest, class_to_idx = load_certified_splits(ns.splits_dir)
    classes = sorted(class_to_idx, key=class_to_idx.get)

    ckpt_path = out_dir / "best_model.pt"
    if ckpt_path.exists() and not ns.overwrite:
        print(f"{ckpt_path} already exists. Use --overwrite, or --output-dir for a new run.", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}; classes: {classes}")
    if cfg.limit_samples:
        print(f"WARNING: --limit-samples={cfg.limit_samples}. Development run, not a real one.")

    train_csv, val_csv = ns.splits_dir / "train.csv", ns.splits_dir / "validation.csv"
    groups = assert_no_group_leakage({"train": train_csv, "validation": val_csv})
    images_root = Path(manifest["images_root"])
    train_ds = make_dataset(train_csv, images_root, class_to_idx, get_train_transform(cfg.image_size), cfg.limit_samples, cfg.seed)
    val_ds = make_dataset(val_csv, images_root, class_to_idx, get_eval_transform(cfg.image_size), cfg.limit_samples, cfg.seed)

    def targets(ds):
        return ds.df["label"].map(class_to_idx).to_numpy()

    def counts(ds):
        t = targets(ds)
        return {c: int((t == i).sum()) for i, c in enumerate(classes)}

    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, cfg.seed, pin)
    val_loader = make_loader(val_ds, cfg.batch_size, False, cfg.num_workers, cfg.seed, pin)
    weights = compute_class_weights(targets(train_ds), len(classes))
    print(f"Train {len(train_ds)} images, validation {len(val_ds)} images")
    print("Class weights (train only): " + ", ".join(f"{c}={w:.2f}" for c, w in zip(classes, weights.tolist())))

    model = build_mobilenet_v3_small(len(classes), pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    (out_dir / "training_config.json").write_text(json.dumps({**asdict(cfg), "architecture": "mobilenet_v3_small"}, indent=2), encoding="utf-8")
    (out_dir / "class_mapping.json").write_text(
        json.dumps({"classes": classes, "class_to_index": class_to_idx, "source": manifest.get("source"),
                    "note": "Classes are the categories supported by the training data only."}, indent=2),
        encoding="utf-8",
    )
    # Split information (counts, grouping, hashes) saved next to the model.
    split_info = {
        "images": {"train": len(train_ds), "validation": len(val_ds)},
        "unique_groups": {"train": groups["train"], "validation": groups["validation"]},
        "class_counts": {"train": counts(train_ds), "validation": counts(val_ds)},
        "grouping": manifest.get("grouping"),
        "split_seed": manifest.get("seed"),
        "files_sha256": {"train.csv": sha256_file(train_csv), "validation.csv": sha256_file(val_csv)},
        "test_split_used_in_training": False,
    }
    (out_dir / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    stages = [("head", cfg.head_epochs, cfg.head_lr)]
    if cfg.unfreeze_blocks > 0 and cfg.finetune_epochs > 0:
        stages.append(("finetune", cfg.finetune_epochs, cfg.finetune_lr))

    history: list[dict] = []
    best = {"macro_f1": -1.0, "epoch": 0}
    epoch_no, interrupted, early = 0, False, []
    param_counts: dict[str, dict] = {}
    started, started_at = time.time(), datetime.now(timezone.utc).isoformat()

    try:
        for stage, n_epochs, lr in stages:
            freeze_backbone(model)
            if stage == "finetune":
                unfreeze_last_blocks(model, cfg.unfreeze_blocks)
            param_counts[stage] = count_parameters(model)
            print(f"\n=== Stage '{stage}': {param_counts[stage]['trainable']:,} trainable parameters, lr={lr} ===")
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=cfg.lr_scheduler_factor, patience=cfg.lr_scheduler_patience)
            stage_best, bad = -1.0, 0
            for _ in range(n_epochs):
                epoch_no += 1
                t0 = time.time()
                tr = run_epoch(model, train_loader, criterion, device, opt, log_every=50, tag=f"[{epoch_no}] train", num_classes=len(classes))
                va = run_epoch(model, val_loader, criterion, device, num_classes=len(classes))
                sched.step(va["macro_f1"])
                row = {"epoch": epoch_no, "stage": stage, "lr": opt.param_groups[0]["lr"], "train_loss": tr["loss"],
                       "train_acc": tr["acc"], "val_loss": va["loss"], "val_acc": va["acc"],
                       "val_macro_f1": va["macro_f1"], "seconds": round(time.time() - t0, 1)}
                history.append(row)
                (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

                is_best = va["macro_f1"] > best["macro_f1"] + MIN_DELTA
                if is_best:
                    best = {"macro_f1": va["macro_f1"], "epoch": epoch_no, "val_loss": va["loss"], "val_acc": va["acc"]}
                    torch.save({"model_state": model.state_dict(), "arch": "mobilenet_v3_small", "classes": classes,
                                "image_size": cfg.image_size, "config": asdict(cfg), "epoch": epoch_no, "val_metrics": va}, ckpt_path)
                print(f"[{epoch_no:>2}] {stage:<8} train loss {tr['loss']:.4f} acc {tr['acc']:.3f} | val loss {va['loss']:.4f} "
                      f"acc {va['acc']:.3f} macroF1 {va['macro_f1']:.3f} | {row['seconds']:.0f}s{'  * best' if is_best else ''}", flush=True)
                if va["macro_f1"] > stage_best + MIN_DELTA:
                    stage_best, bad = va["macro_f1"], 0
                else:
                    bad += 1
                    if bad >= cfg.early_stopping_patience:
                        print(f"Early stopping in stage '{stage}'.")
                        early.append(stage)
                        break
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Saving what was completed.")

    duration = time.time() - started
    run_info = {
        "status": "interrupted" if interrupted else "completed",
        "started_at_utc": started_at,
        "training_duration_seconds": round(duration, 1),
        "epochs_run": epoch_no,
        "stopped_early_in_stages": early,
        "best_checkpoint": {**best, "selection_metric": "validation macro-F1"} if best["epoch"] else None,
        "random_seed": cfg.seed,
        "device": str(device),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "numpy": np.__version__, "platform": platform.platform()},
        "git_commit": git_commit(ML_DIR),
        "model": {"architecture": "torchvision mobilenet_v3_small",
                  "pretrained_weights": "IMAGENET1K_V1" if cfg.pretrained else "none (random init)",
                  "num_classes": len(classes), "parameters": param_counts},
        "loss": "CrossEntropyLoss with inverse-frequency class weights (train split only)",
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau on validation macro-F1",
        "class_weights": dict(zip(classes, [round(w, 4) for w in weights.tolist()])),
        "dataset": {**split_info, "limit_samples": cfg.limit_samples},
        "validation_usage": "early stopping, learning-rate schedule and best-checkpoint selection only",
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"\nFinished in {duration / 60:.1f} min. Best validation macro-F1 {best['macro_f1']:.3f} at epoch {best['epoch']}.")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
