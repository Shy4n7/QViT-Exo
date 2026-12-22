"""PyTorch Dataset over the folders written by scripts/build_dataset.py.

processed_dir/<koi, dots replaced by underscores>/
    image.npy      (channels, 64, 64)
    features.npy   (n_features,)
    views.npy      (2, 2001)

The split CSV needs ``kepoi_name`` and ``koi_disposition``; ``kepid`` is read
when present so that folds can be split by star.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

LABEL_MAP: dict[str, int] = {"CONFIRMED": 1, "FALSE POSITIVE": 0}
SCALING_FILE = "feature_scaling.npz"
VIT_SIZE = 224


def resize_for_vit(image: torch.Tensor) -> torch.Tensor:
    """(C, H, W) or (B, C, H, W) to the ViT input size. Training and scoring must share this."""
    batch = image if image.dim() == 4 else image[None]
    out = F.interpolate(batch, size=(VIT_SIZE, VIT_SIZE), mode="bilinear", align_corners=False)
    return out if image.dim() == 4 else out[0]


def sample_dir(processed_dir: str | Path, koi_name: str) -> Path:
    return Path(processed_dir) / koi_name.replace(".", "_")


def load_scaling(checkpoint: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of the training features, saved beside every checkpoint."""
    path = Path(checkpoint).with_name(SCALING_FILE)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Retrain the model: training writes it beside the checkpoint.")
    with np.load(path) as f:
        return f["mean"], f["std"]


class ExoplanetDataset(Dataset):
    """Yields (image, features, label); features are standardised when ``scaling`` is given.

    With ``skip_missing`` samples that were never built are left out instead of raising.
    """

    def __init__(
        self,
        split_csv_path: str,
        processed_dir: str,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        skip_missing: bool = False,
        scaling: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self._processed_dir = Path(processed_dir)
        self._transform = transform
        self._scaling = scaling

        df = pd.read_csv(split_csv_path)
        unknown = set(df["koi_disposition"]) - set(LABEL_MAP)
        if unknown:
            raise ValueError(f"Unknown disposition(s) {sorted(map(str, unknown))}; expected {list(LABEL_MAP)}.")
        if skip_missing:
            built = [all((sample_dir(processed_dir, k) / f).exists() for f in ("image.npy", "features.npy"))
                     for k in df["kepoi_name"]]
            df = df[built]
        self.names: list[str] = df["kepoi_name"].tolist()
        self.labels = df["koi_disposition"].map(LABEL_MAP).to_numpy(int)
        self.stars = (df["kepid"] if "kepid" in df else df["kepoi_name"]).to_numpy()

    def __len__(self) -> int:
        return len(self.names)

    def _load(self, idx: int, file: str) -> np.ndarray:
        path = sample_dir(self._processed_dir, self.names[idx]) / file
        if not path.exists():
            raise FileNotFoundError(f"{file} not found for KOI '{self.names[idx]}': {path}")
        return np.load(path).astype(np.float32)

    def views(self, idx: int) -> np.ndarray:
        """(2, 2001) folded light curve: whole orbit, then the zoom on the transit."""
        return self._load(idx, "views.npy")

    def features(self) -> np.ndarray:
        """Unscaled features of every sample, (N, n_features)."""
        return np.stack([self._load(i, "features.npy") for i in range(len(self))])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        image = torch.from_numpy(self._load(idx, "image.npy"))
        if self._transform is not None:
            image = self._transform(image)
        features = self._load(idx, "features.npy")
        if self._scaling is not None:
            mean, std = self._scaling
            features = ((features - mean) / std).astype(np.float32)
        return image, torch.from_numpy(features), int(self.labels[idx])
