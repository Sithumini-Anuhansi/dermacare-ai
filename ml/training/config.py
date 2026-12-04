"""Shared constants and the training configuration for the skin classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
SKIN_DATA_DIR = ML_DIR / "datasets" / "skin"
PREPARED_DIR = SKIN_DATA_DIR / "prepared"
MODEL_DIR = ML_DIR / "models" / "skin"
EVAL_DIR = ML_DIR / "evaluation" / "skin"

# Fixed class order. The index in this list is the label index everywhere (training, evaluation, inference).
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

CLASS_DESCRIPTIONS = {
    "MEL": "Melanoma",
    "NV": "Melanocytic nevus",
    "BCC": "Basal cell carcinoma",
    "AKIEC": "Actinic keratosis / intraepithelial carcinoma group (see ASSUMPTION below)",
    "BKL": "Benign keratosis-like lesion",
    "DF": "Dermatofibroma",
    "VASC": "Vascular lesion",
}

# The prepared CSVs carry the finest diagnosis found in the ISIC-archive metadata (8 classes).
# They are mapped to the 7 HAM10000 classes here, at load time. The CSV files are not changed.
#
# ASSUMPTION: the original HAM10000 class `akiec` is "actinic keratoses and intraepithelial carcinoma /
# Bowen's disease". This dataset version lists "Solar or actinic keratosis" and "Squamous cell carcinoma, NOS"
# separately, and does not say whether the SCC rows are in situ. Both are merged into AKIEC to follow the
# standard 7-class scheme. The SCC rows may therefore include invasive SCC, so AKIEC here is a coarse group.
RAW_TO_CLASS = {
    "Melanoma, NOS": "MEL",
    "Nevus": "NV",
    "Basal cell carcinoma": "BCC",
    "Solar or actinic keratosis": "AKIEC",
    "Squamous cell carcinoma, NOS": "AKIEC",
    "Pigmented benign keratosis": "BKL",
    "Dermatofibroma": "DF",
    "Benign soft tissue proliferations - Vascular": "VASC",
}

# A class with fewer test images than this gets a "insufficient samples" warning in the evaluation.
MIN_TEST_SAMPLES_PER_CLASS = 30


@dataclass
class TrainConfig:
    seed: int = 42
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4

    # Stage 1: backbone frozen, only the new classifier is trained.
    head_epochs: int = 5
    head_lr: float = 1e-3
    # Stage 2: the last `unfreeze_blocks` feature blocks are unfrozen. Set 0 to skip fine-tuning.
    finetune_epochs: int = 15
    finetune_lr: float = 1e-4
    unfreeze_blocks: int = 3

    weight_decay: float = 1e-4
    # Early stopping and LR scheduling both watch validation macro-F1 (accuracy is misleading at this imbalance).
    early_stopping_patience: int = 5
    lr_scheduler_patience: int = 2
    lr_scheduler_factor: float = 0.5

    pretrained: bool = True
    # Development only: use a random subset of each split. Never use for a real run.
    limit_samples: int | None = None
