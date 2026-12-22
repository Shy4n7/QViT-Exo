"""How far predicted probabilities are from observed frequencies."""

from __future__ import annotations

import numpy as np


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Mean gap between predicted planet probability and planet fraction, over equal-width bins."""
    which = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    return float(sum(
        abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean()
        for b in range(n_bins) if (which == b).any()
    ))


def threshold_for_recall(y: np.ndarray, p: np.ndarray, recall: float) -> float:
    """Highest threshold that keeps at least ``recall`` of the planets in this sample."""
    return float(np.quantile(p[y == 1], 1 - recall, method="lower"))
