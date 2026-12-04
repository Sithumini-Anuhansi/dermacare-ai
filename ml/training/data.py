from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from preprocessing.dataset import SkinLesionDataset
from preprocessing.transforms import get_eval_transform, get_train_transform
from training.config import CLASSES, RAW_TO_CLASS, SKIN_DATA_DIR
from training.utils import worker_init_fn


class MappedSkinDataset(SkinLesionDataset):
    """SkinLesionDataset whose raw diagnosis labels are mapped to the 7 model classes."""

    def __init__(self, split_csv: Path, transform=None, limit_samples: int | None = None, seed: int = 42):
        super().__init__(split_csv, SKIN_DATA_DIR, {c: i for i, c in enumerate(CLASSES)}, transform)

        unknown = sorted(set(self.df["label"]) - set(RAW_TO_CLASS))
        if unknown:
            raise ValueError(f"Labels without a class mapping in {split_csv.name}: {unknown}")
        self.df["label"] = self.df["label"].map(RAW_TO_CLASS)
        if limit_samples is not None and limit_samples < len(self.df):
            self.df = self.df.sample(limit_samples, random_state=seed).reset_index(drop=True)

    @property
    def targets(self) -> np.ndarray:
        return self.df["label"].map(self.class_to_idx).to_numpy()


def class_counts(targets: np.ndarray) -> dict[str, int]:
    return {c: int((targets == i).sum()) for i, c in enumerate(CLASSES)}


def compute_class_weights(train_targets: np.ndarray, num_classes: int = len(CLASSES)) -> torch.Tensor:
    """'Balanced' inverse-frequency weights from the TRAINING split only: n / (K * n_c)."""
    counts = np.bincount(train_targets, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def assert_no_group_leakage(csv_paths: dict[str, Path]) -> dict[str, int]:
    """Verify that no lesion_id and no image_id appears in more than one split. Reads ids only."""
    ids = {name: pd.read_csv(p, usecols=["image_id", "lesion_id"]) for name, p in csv_paths.items()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            lesion_overlap = set(ids[a]["lesion_id"].dropna()) & set(ids[b]["lesion_id"].dropna())
            image_overlap = set(ids[a]["image_id"]) & set(ids[b]["image_id"])
            if lesion_overlap or image_overlap:
                raise RuntimeError(
                    f"Data leakage between {a} and {b}: {len(lesion_overlap)} shared lesions, "
                    f"{len(image_overlap)} shared images. Re-run the dataset preparation."
                )
    return {name: int(df["lesion_id"].nunique()) for name, df in ids.items()}


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int, pin_memory: bool) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init_fn,
        generator=g,
    )


__all__ = [
    "MappedSkinDataset",
    "assert_no_group_leakage",
    "class_counts",
    "compute_class_weights",
    "get_eval_transform",
    "get_train_transform",
    "make_loader",
]
