"""PyTorch Dataset over the split CSVs produced by prepare_skin_dataset.py (requires torch)."""

import json
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class SkinLesionDataset(Dataset):
    def __init__(
        self,
        split_csv: str | Path,
        images_root: str | Path,
        label_map: str | Path | dict[str, int],
        transform=None,
    ):
        """`label_map` is a class-name -> index dict, or the path of a JSON file containing one."""
        self.df = pd.read_csv(split_csv)
        self.images_root = Path(images_root)
        if isinstance(label_map, dict):
            self.class_to_idx = dict(label_map)
        else:
            self.class_to_idx = json.loads(Path(label_map).read_text(encoding="utf-8"))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        with Image.open(self.images_root / row["image_path"]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.class_to_idx[row["label"]]
