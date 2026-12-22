"""Conformal sets, abstention numbers and calibration error."""
import numpy as np
import pytest

from src.uq.calibration import expected_calibration_error, threshold_for_recall
from src.uq.conformal import binomial_interval, prediction_sets, summarise


def scored_sample(rng, n):
    """Labels and imperfect planet probabilities."""
    y = (rng.random(n) < 0.36).astype(int)
    return y, 1 / (1 + np.exp(-(2.0 * y - 1.0 + rng.normal(0, 1.3, n))))


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.30])
def test_each_class_reaches_its_target_on_unseen_samples(alpha):
    """Averaged over many draws, never scoring the samples used to calibrate."""
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(200):
        (y_cal, p_cal), (y, p) = scored_sample(rng, 400), scored_sample(rng, 400)
        runs.append(summarise(prediction_sets(y_cal, p_cal, p, alpha), y, p))
    for key in ("coverage_planets", "coverage_false_positives"):
        coverage = np.mean([r[key] for r in runs])
        assert 1 - alpha - 0.005 < coverage < 1 - alpha + 0.02


def test_too_few_calibration_samples_keeps_the_label():
    sets = prediction_sets(np.array([0, 1, 1]), np.array([0.1, 0.9, 0.8]), np.array([0.01, 0.99]), alpha=0.1)
    assert sets.all()


def test_abstention_baseline_uses_the_likelier_label():
    y = np.array([0, 0, 0, 0, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9, 0.9])
    sets = np.array([[1, 0], [1, 1], [1, 1], [0, 1], [0, 1]], bool)
    out = summarise(sets, y, p)
    assert out["fpr_all"] == pytest.approx(0.5)  # counting unsure samples as planets would give 0.75
    assert out["fpr_when_confident"] == pytest.approx(0.5)
    assert out["abstained"] == pytest.approx(0.4)
    assert out["coverage"] == pytest.approx(0.8)


def test_interval_contains_the_estimate_and_handles_extremes():
    low, high = binomial_interval(883, 1000)
    assert low < 0.883 < high < 0.905
    assert binomial_interval(0, 10)[0] == 0 and binomial_interval(10, 10)[1] == 1


def test_calibration_error():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert expected_calibration_error(y, np.full(10, 0.3)) == pytest.approx(0)
    assert expected_calibration_error(y, np.full(10, 0.8)) == pytest.approx(0.5)
    assert expected_calibration_error(np.array([1]), np.array([1.0])) == 0


def test_threshold_keeps_the_requested_recall():
    y, p = scored_sample(np.random.default_rng(1), 500)
    assert (p[y == 1] >= threshold_for_recall(y, p, 0.95)).mean() >= 0.95
