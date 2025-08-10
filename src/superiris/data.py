from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset


def load_png_grayscale(path: str, size: int = 64) -> np.ndarray:
    img = Image.open(path).convert("L")
    # many ZTF stamps are ~63x63; pad/resize to square size
    img = ImageOps.pad(img, (size, size), method=Image.BILINEAR, color=0, centering=(0.5, 0.5))
    arr = np.asarray(img, dtype=np.float32)
    # robust normalize per-image
    p1, p99 = np.percentile(arr, [1, 99])
    denom = max(p99 - p1, 1e-6)
    arr = (arr - p1) / denom
    arr = np.clip(arr, 0.0, 1.0)
    return arr


class StampTripletDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str,
        image_size: int = 64,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.df = pd.read_csv(manifest_csv)
        self.image_size = image_size
        self.transform = transform

        required_cols = [
            "science_path",
            "template_path",
            "difference_path",
            "label",
        ]
        for c in required_cols:
            if c not in self.df.columns:
                raise ValueError(f"Manifest missing column {c}")

        # Drop rows where any file is missing
        exists_mask = self.df.apply(
            lambda r: os.path.exists(r["science_path"]) and os.path.exists(r["template_path"]) and os.path.exists(r["difference_path"]),
            axis=1,
        )
        self.df = self.df[exists_mask].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        s = load_png_grayscale(row["science_path"], size=self.image_size)
        t = load_png_grayscale(row["template_path"], size=self.image_size)
        d = load_png_grayscale(row["difference_path"], size=self.image_size)
        # Stack as channels: (3, H, W)
        x = np.stack([s, t, d], axis=0)
        x = torch.from_numpy(x).float()
        y = torch.tensor([float(row["label"])], dtype=torch.float32)
        if self.transform is not None:
            x = self.transform(x)
        return x, y

