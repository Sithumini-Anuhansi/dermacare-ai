"""Paths and defaults for the hair/scalp module (MobileNetV3-Small)."""

from __future__ import annotations

from dataclasses import dataclass

from training.config import ML_DIR

HAIR_DATA_DIR = ML_DIR / "datasets" / "hair"
HAIR_PREPARED_DIR = HAIR_DATA_DIR / "prepared"
HAIR_MODEL_DIR = ML_DIR / "models" / "hair"
HAIR_EVAL_DIR = ML_DIR / "evaluation" / "hair"

# A class needs at least this many independent cases (not images) across all splits. At a 15% test share this
# gives about 30 test cases per class, the same floor the skin evaluation uses to flag unreliable metrics.
MIN_CASES_PER_CLASS = 200
MIN_CLASSES = 2
MIN_TEST_SAMPLES_PER_CLASS = 30


@dataclass
class HairTrainConfig:
    architecture: str = "mobilenet_v3_small"
    seed: int = 42
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4

    # Stage 1: backbone frozen, only the new classifier is trained.
    head_epochs: int = 5
    head_lr: float = 1e-3
    # Stage 2: the last `unfreeze_blocks` feature blocks are unfrozen. 0 skips fine-tuning.
    finetune_epochs: int = 15
    finetune_lr: float = 1e-4
    unfreeze_blocks: int = 3

    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    lr_scheduler_patience: int = 2
    lr_scheduler_factor: float = 0.5

    pretrained: bool = True
    limit_samples: int | None = None  # development only
