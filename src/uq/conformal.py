"""Split conformal prediction for planet / false positive, with one threshold per class.

A sample gets every label whose score 1 - p(label) is no larger than the
calibration quantile of that label. When calibration and test samples come from
the same population and neither was used for training or early stopping, each
true class is covered at least 1 - alpha of the time on average.

Sets with both labels, or none, mean "uncertain, a person should look".
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def _class_probability(p_planet: np.ndarray, label: int) -> np.ndarray:
    return p_planet if label == 1 else 1 - p_planet


def prediction_sets(y_cal: np.ndarray, p_cal: np.ndarray, p: np.ndarray, alpha: float) -> np.ndarray:
    """Boolean (N, 2): is label 0 / label 1 in the set of each sample?"""
    sets = np.ones((len(p), 2), bool)
    for label in (0, 1):
        scores = 1 - _class_probability(p_cal, label)[y_cal == label]
        level = np.ceil((len(scores) + 1) * (1 - alpha)) / max(len(scores), 1)
        if level <= 1:  # too few calibration samples for this alpha: keep the label everywhere
            sets[:, label] = 1 - _class_probability(p, label) <= np.quantile(scores, level, method="higher")
    return sets


def binomial_interval(hits: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a proportion."""
    tail = (1 - confidence) / 2
    low = beta.ppf(tail, hits, n - hits + 1) if hits else 0.0
    high = beta.ppf(1 - tail, hits + 1, n - hits) if hits < n else 1.0
    return float(low), float(high)


def summarise(sets: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    """Coverage and the effect of abstaining.

    ``fpr_all`` answers every sample with its more likely label, so the only
    thing abstaining changes is which samples are answered.
    """
    covered = sets[np.arange(len(y)), y]
    single = sets.sum(axis=1) == 1
    guess = p >= 0.5
    negatives = y == 0

    def rate(mask: np.ndarray, among: np.ndarray) -> float | None:
        return float(mask[among].mean()) if among.any() else None

    answered_planet = sets[:, 1] & single
    return {
        "coverage": float(covered.mean()),
        "coverage_95ci": binomial_interval(int(covered.sum()), len(y)),
        "coverage_planets": rate(covered, y == 1),
        "coverage_false_positives": rate(covered, negatives),
        "abstained": float(1 - single.mean()),
        "accuracy_all": float((guess == y).mean()),
        "accuracy_when_confident": rate(covered, single),
        "fpr_all": rate(guess, negatives),
        "fpr_when_confident": rate(answered_planet, negatives & single),
    }
