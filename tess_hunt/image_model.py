"""The image model of scripts/train_pixel_vit.py, combined with the score of the light-curve models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.models.pixel_vit import PixelCNN, PixelViT

from .pixels import CUTOUT, PSF_SIGMA

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"pixel_vit": PixelViT, "pixel_cnn": PixelCNN}


def to_input(saved) -> np.ndarray:
    """(3, 15, 15): difference in units of its noise, average image, and where the target is."""
    y, x = np.mgrid[:CUTOUT, :CUTOUT]
    tx, ty = saved["target"]
    average = np.log10(np.clip(saved["average"] - np.min(saved["average"]), 0, None) + 1)
    return np.stack([np.arcsinh(saved["difference"] / saved["noise"]), average / max(average.max(), 1e-6),
                     np.exp(-0.5 * ((x - tx) ** 2 + (y - ty) ** 2) / PSF_SIGMA ** 2)]).astype(np.float32)


@torch.no_grad()
def predict(model, x: np.ndarray) -> np.ndarray:
    """Mean over the eight orientations."""
    model.eval()
    x = torch.from_numpy(x).to(DEVICE)
    views = [torch.rot90(f, k, (2, 3)) for f in (x, x.flip(3)) for k in range(4)]
    return torch.stack([model(v).sigmoid() for v in views]).mean(0).cpu().numpy()


def load_model(name: str, seed: int, folder: Path) -> torch.nn.Module:
    model = MODELS[name]().to(DEVICE)
    model.load_state_dict(torch.load(folder / f"{name}_seed{seed}.pt", map_location=DEVICE, weights_only=True))
    return model


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def combined_inputs(base: np.ndarray, pixel: np.ndarray, usable: np.ndarray) -> np.ndarray:
    return np.column_stack([logit(base), np.where(usable, logit(pixel), 0.0)])


class ImageModel:
    """Turns the light-curve score and the images of a signal into one planet probability."""

    def __init__(self, models_dir: Path, results: Path, seeds=(0, 1, 2)):
        report = json.loads(results.read_text())
        self.models = [load_model(report["chosen"], seed, models_dir) for seed in seeds]
        self.weights, self.threshold = report["weights"], report["trees_cnn_and_pixels"]["threshold"]

    def pixel_score(self, images: list[dict | None]) -> tuple[np.ndarray, np.ndarray]:
        """(score of the images alone, whether there were any)"""
        usable = np.array([i is not None for i in images], bool)
        pixel = np.full(len(images), 0.5)
        if usable.any():
            x = np.stack([to_input(i) for i in images if i is not None])
            pixel[usable] = np.mean([predict(m, x) for m in self.models], axis=0)
        return pixel, usable

    def combine(self, base: np.ndarray, images: list[dict | None]) -> np.ndarray:
        """images: what pixel_images returned per signal; without images only the light curve counts."""
        x = combined_inputs(np.asarray(base, float), *self.pixel_score(images))
        total = x @ [self.weights["trees_cnn"], self.weights["pixels"]] + self.weights["intercept"]
        return 1 / (1 + np.exp(-total))
