"""The hunt's judge: only a few rules can reject a signal alone, trained models weigh the other checks.

Three views of a signal are averaged (trees on the light curve, trees that also
see the values of the checks, and a multi-branch network) and then combined with
the image model. scripts/train_weighed.py trains it and fixes the limit.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.models.multi_view_cnn import MultiViewCNN

from .dip_views import DipViews, build_signal, dip_features
from .image_model import DEVICE, ImageModel, combined_inputs

FILE = "weighed.joblib"
# These cost almost no planets on the stars outside the blind test. The last two only exist for stars with many sectors (steady.py).
STRICT = {"snr>=7.1", "n_transits>=2", "orbit_outside_star", "not_sinusoid", "not_short_wave", "not_too_short", "rp<3RJ", "no_known_neighbour_match",
          "stands_out", "even_dips"}
BATCH = 512


def passes_strict(failed) -> bool:
    """failed: the names of the failed checks, joined with ';' (empty or NaN if none)."""
    return not (isinstance(failed, str) and STRICT & set(failed.split(";")))


def trees_input(features: np.ndarray, dips: list[DipViews]) -> np.ndarray:
    return np.column_stack([features, np.stack([dip_features(d) for d in dips])])


def checks_input(rows: pd.DataFrame, names: list[str]) -> np.ndarray:
    return rows[[f"chk_{n}" for n in names] + ["odd_even_difference", "rank"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def network_input(views: np.ndarray, features: np.ndarray, dips: list[DipViews] | None = None) -> dict[str, torch.Tensor]:
    orbit = views[:, :1, :2000].astype(np.float32).reshape(len(views), 1, 400, 5).mean(-1)
    x = {"orbit": orbit, "zoom": views[:, 1:, :201], "numbers": features}
    if dips is not None:
        x |= {"dips": np.stack([d.views for d in dips]), "river": np.stack([d.river for d in dips])[:, None]}
    return {k: torch.from_numpy(np.nan_to_num(np.asarray(v, np.float32))).to(DEVICE) for k, v in x.items()}


@torch.no_grad()
def network_score(model: MultiViewCNN, x: dict[str, torch.Tensor]) -> np.ndarray:
    model.eval()
    parts = [model(**{k: v[i:i + BATCH] for k, v in x.items()}).softmax(1)[:, 1] for i in range(0, len(x["orbit"]), BATCH)]
    return torch.cat(parts).cpu().numpy()


def trees_score(trees: list, x: np.ndarray) -> np.ndarray:
    return np.mean([t.predict_proba(x)[:, 1] for t in trees], axis=0)


class WeighedModel:
    def __init__(self, folder: Path, image_results: Path):
        saved = joblib.load(folder / FILE)
        self.trees, self.check_trees, self.checks = saved["trees"], saved["check_trees"], saved["checks"]
        self.combine, self.limit = saved["combine"], saved["limit"]
        self.scaling = dict(np.load(folder / "feature_scaling.npz"))
        self.images = ImageModel(folder, image_results)
        self.networks = []
        for group in saved["networks"]:  # one group stopped early on val, the other on cal
            self.networks.append([MultiViewCNN().to(DEVICE) for _ in group])
            for model, weights in zip(self.networks[-1], group):
                model.load_state_dict(weights)

    def score(self, rows: pd.DataFrame, views: np.ndarray, features: np.ndarray, dips: list[DipViews], images: list[dict | None]) -> np.ndarray:
        features = ((features - self.scaling["mean"]) / self.scaling["std"]).astype(np.float32)
        table, x = trees_input(features, dips), network_input(views, features, dips)
        trees = trees_score(self.trees, table) + trees_score(self.check_trees, np.column_stack([table, checks_input(rows, self.checks)]))
        pixel, usable = self.images.pixel_score(images)
        answers = [self.combine.predict_proba(combined_inputs((trees + np.mean([network_score(m, x) for m in group], axis=0)) / 3, pixel, usable))[:, 1]
                   for group in self.networks]
        return np.mean(answers, axis=0)

    def score_signals(self, rows: pd.DataFrame, paths: dict[int, list[str]], images: dict, workers: int) -> pd.Series:
        """rows: columns of a hunt signal plus rank, period, epoch, duration (days), radius, teff; images by row index."""
        rows = rows[rows["tic"].isin(paths)]
        with ProcessPoolExecutor(workers) as pool:
            built = list(pool.map(build_signal, [(row, paths[row["tic"]]) for row in rows.to_dict("records")], chunksize=4))
        ok = [b is not None for b in built]
        rows, built = rows[ok], [b for b in built if b is not None]
        if not built:
            return pd.Series(dtype=float)
        views, features, dips = zip(*built)
        return pd.Series(self.score(rows, np.stack(views), np.stack(features), list(dips), [images.get(i) for i in rows.index]), index=rows.index)


def load(folder: Path, image_results: Path) -> WeighedModel | None:
    """None if it was not trained."""
    return WeighedModel(folder, image_results) if (folder / FILE).exists() else None
