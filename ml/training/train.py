"""Train the EfficientNet-B0 skin-lesion classifier (transfer learning).

Run from ml/:
    python -m training.train

Only train.csv (fitting) and validation.csv (early stopping, LR schedule, best-checkpoint choice) are read.
test.csv is never opened here. Use training.evaluate for the final test evaluation.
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
from sklearn.metrics import f1_score

from training.config import CLASS_DESCRIPTIONS, CLASSES, ML_DIR, MODEL_DIR, PREPARED_DIR, RAW_TO_CLASS, TrainConfig
from training.data import (
    MappedSkinDataset,
    assert_no_group_leakage,
    class_counts,
    compute_class_weights,
    get_eval_transform,
    get_train_transform,
    make_loader,
)
from training.model import build_model, count_parameters, freeze_backbone, set_train_mode, unfreeze_last_blocks
from training.utils import get_device, git_commit, set_seed, sha256_file

MIN_DELTA = 1e-4


def run_epoch(model, loader, criterion, device, optimizer=None, log_every: int = 0, tag: str = "", num_classes: int = len(CLASSES)):
    training = optimizer is not None
    if training:
        set_train_mode(model)
    else:
        model.eval()

    loss_sum, n = 0.0, 0
    preds, targets = [], []
    start = time.time()
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(y.cpu().numpy())
            if log_every and i % log_every == 0:
                print(f"    {tag} batch {i}/{len(loader)}  loss {loss_sum / n:.4f}  ({time.time() - start:.0f}s)", flush=True)

    preds, targets = np.concatenate(preds), np.concatenate(targets)
    return {
        "loss": loss_sum / n,
        "acc": float((preds == targets).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro", labels=range(num_classes), zero_division=0)),
    }


def parse_args() -> tuple[TrainConfig, argparse.Namespace]:
    d = TrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        if f.name == "pretrained":
            continue
        default = getattr(d, f.name)
        typ = int if f.name == "limit_samples" else type(default)
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=typ, default=default)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke tests only)")
    ap.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing best_model.pt")
    ns = ap.parse_args()
    cfg = TrainConfig(**{f.name: getattr(ns, f.name) for f in fields(TrainConfig) if f.name != "pretrained"})
    cfg.pretrained = not ns.no_pretrained
    return cfg, ns


def main() -> int:
    cfg, ns = parse_args()
    out_dir: Path = ns.output_dir
    ckpt_path = out_dir / "best_model.pt"
    if ckpt_path.exists() and not ns.overwrite:
        print(f"{ckpt_path} already exists. Use --overwrite to replace it, or --output-dir for a new run.", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if cfg.limit_samples:
        print(f"WARNING: --limit-samples={cfg.limit_samples}. This is a development run, not a real one.")

    # ---- data (train + validation only)
    train_csv, val_csv = PREPARED_DIR / "train.csv", PREPARED_DIR / "validation.csv"
    lesions = assert_no_group_leakage({"train": train_csv, "validation": val_csv})
    print("Leakage check passed (train vs validation: no shared lesion or image).")

    train_ds = MappedSkinDataset(train_csv, get_train_transform(cfg.image_size), cfg.limit_samples, cfg.seed)
    val_ds = MappedSkinDataset(val_csv, get_eval_transform(cfg.image_size), cfg.limit_samples, cfg.seed)
    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, cfg.seed, pin)
    val_loader = make_loader(val_ds, cfg.batch_size, False, cfg.num_workers, cfg.seed, pin)

    train_counts, val_counts = class_counts(train_ds.targets), class_counts(val_ds.targets)
    weights = compute_class_weights(train_ds.targets)
    print(f"Train {len(train_ds)} images, validation {len(val_ds)} images")
    print("Class weights (from train only): " + ", ".join(f"{c}={w:.2f}" for c, w in zip(CLASSES, weights.tolist())))

    # ---- model
    model = build_model(len(CLASSES), pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    # ---- configuration and class mapping are saved up front, so an interrupted run is still documented
    (out_dir / "training_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "class_mapping.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "class_to_index": {c: i for i, c in enumerate(CLASSES)},
                "descriptions": CLASS_DESCRIPTIONS,
                "raw_label_to_class": RAW_TO_CLASS,
                "note": "AKIEC merges 'Solar or actinic keratosis' and 'Squamous cell carcinoma, NOS'. See training/config.py.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stages = [("head", cfg.head_epochs, cfg.head_lr)]
    if cfg.unfreeze_blocks > 0 and cfg.finetune_epochs > 0:
        stages.append(("finetune", cfg.finetune_epochs, cfg.finetune_lr))

    history: list[dict] = []
    best = {"macro_f1": -1.0, "epoch": 0}
    epoch_no = 0
    started = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    interrupted = False
    stopped_early_in: list[str] = []
    param_counts: dict[str, dict] = {}

    try:
        for stage, n_epochs, lr in stages:
            freeze_backbone(model)
            if stage == "finetune":
                unfreeze_last_blocks(model, cfg.unfreeze_blocks)
            param_counts[stage] = count_parameters(model)
            print(f"\n=== Stage '{stage}': {param_counts[stage]['trainable']:,} trainable parameters, lr={lr} ===")

            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=cfg.lr_scheduler_factor, patience=cfg.lr_scheduler_patience
            )
            stage_best, bad_epochs = -1.0, 0

            for _ in range(n_epochs):
                epoch_no += 1
                t0 = time.time()
                tr = run_epoch(model, train_loader, criterion, device, optimizer, log_every=50, tag=f"[{epoch_no}] train")
                va = run_epoch(model, val_loader, criterion, device)
                scheduler.step(va["macro_f1"])

                row = {
                    "epoch": epoch_no,
                    "stage": stage,
                    "lr": optimizer.param_groups[0]["lr"],
                    "train_loss": tr["loss"],
                    "train_acc": tr["acc"],
                    "val_loss": va["loss"],
                    "val_acc": va["acc"],
                    "val_macro_f1": va["macro_f1"],
                    "seconds": round(time.time() - t0, 1),
                }
                history.append(row)
                (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

                is_best = va["macro_f1"] > best["macro_f1"] + MIN_DELTA
                if is_best:
                    best = {"macro_f1": va["macro_f1"], "epoch": epoch_no, "val_loss": va["loss"], "val_acc": va["acc"]}
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "arch": "efficientnet_b0",
                            "classes": CLASSES,
                            "image_size": cfg.image_size,
                            "config": asdict(cfg),
                            "epoch": epoch_no,
                            "val_metrics": va,
                        },
                        ckpt_path,
                    )
                print(
                    f"[{epoch_no:>2}] {stage:<8} train loss {tr['loss']:.4f} acc {tr['acc']:.3f} | "
                    f"val loss {va['loss']:.4f} acc {va['acc']:.3f} macroF1 {va['macro_f1']:.3f} | "
                    f"{row['seconds']:.0f}s{'  * best' if is_best else ''}",
                    flush=True,
                )

                if va["macro_f1"] > stage_best + MIN_DELTA:
                    stage_best, bad_epochs = va["macro_f1"], 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= cfg.early_stopping_patience:
                        print(f"Early stopping in stage '{stage}' (no improvement for {bad_epochs} epochs).")
                        stopped_early_in.append(stage)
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
        "stopped_early_in_stages": stopped_early_in,
        "best_checkpoint": {**best, "selection_metric": "validation macro-F1"} if best["epoch"] else None,
        "random_seed": cfg.seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "git_commit": git_commit(ML_DIR),
        "model": {
            "architecture": "torchvision efficientnet_b0",
            "pretrained_weights": "IMAGENET1K_V1" if cfg.pretrained else "none (random init)",
            "num_classes": len(CLASSES),
            "parameters": param_counts,
        },
        "loss": "CrossEntropyLoss with inverse-frequency class weights (train split only)",
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau on validation macro-F1",
        "class_weights": dict(zip(CLASSES, [round(w, 4) for w in weights.tolist()])),
        "dataset": {
            "split_source": "ml/preprocessing/prepare_skin_dataset.py (grouped by lesion_id, stratified, 70/15/15)",
            "split_files_sha256": {"train.csv": sha256_file(train_csv), "validation.csv": sha256_file(val_csv)},
            "images": {"train": len(train_ds), "validation": len(val_ds)},
            "unique_lesions": {"train": lesions["train"], "validation": lesions["validation"]},
            "class_counts": {"train": train_counts, "validation": val_counts},
            "limit_samples": cfg.limit_samples,
            "patient_level_grouping": False,
            "patient_level_grouping_note": "The metadata has no patient identifier. Splits are lesion-level only.",
            "test_split_used_in_training": False,
        },
        "validation_usage": "early stopping, learning-rate schedule and best-checkpoint selection only",
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"\nFinished in {duration / 60:.1f} min. Best validation macro-F1 {best['macro_f1']:.3f} at epoch {best['epoch']}.")
    print(f"Outputs: {out_dir}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
