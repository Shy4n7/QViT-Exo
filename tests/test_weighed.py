import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.data.views import N_FEATURES
from src.models.multi_view_cnn import MultiViewCNN
from tess_hunt import weighed
from tess_hunt.dip_views import BINS, RIVER_ROWS, VIEWS, DipViews

N = 6


def run_tess_hunt():
    spec = importlib.util.spec_from_file_location("run_tess_hunt", Path("scripts/run_tess_hunt.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_strict_rules_reject_alone():
    assert weighed.passes_strict("") and weighed.passes_strict(float("nan"))
    assert weighed.passes_strict("odd_even_equal;secondary<3sig;duration_ok")
    assert not weighed.passes_strict("odd_even_equal;not_too_short")
    assert not weighed.passes_strict("not_short_wave")
    assert weighed.passes_strict("rp<2RJ")  # two known planets measure slightly above 2 Jupiter radii
    assert not weighed.passes_strict("rp<2RJ;rp<3RJ")


class NoImages:
    def __init__(self, *_):
        pass

    def pixel_score(self, images):
        return np.full(len(images), 0.5), np.zeros(len(images), bool)


@pytest.fixture
def signals():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"chk_sde>=8": rng.normal(9, 1, N), "chk_rp<2RJ": [None, *rng.random(N - 1)], "odd_even_difference": rng.random(N), "rank": 0})
    dips = [DipViews(rng.normal(size=(len(VIEWS), BINS)).astype(np.float16), rng.normal(size=(RIVER_ROWS, BINS)).astype(np.float16), 3) for _ in range(N)]
    return rows, rng.normal(size=(N, 2, 2001)).astype(np.float16), rng.normal(size=(N, N_FEATURES)).astype(np.float32), dips


def test_saved_model_scores_signals_one_by_one_as_together(tmp_path, monkeypatch, signals):
    rows, views, features, dips = signals
    assert weighed.load(tmp_path, tmp_path) is None
    y, names = np.arange(N) % 2, ["sde>=8", "rp<2RJ"]
    table = weighed.trees_input(features, dips)
    fit = lambda x: [HistGradientBoostingClassifier(max_iter=2, min_samples_leaf=1).fit(x, y)]
    joblib.dump({"trees": fit(table), "check_trees": fit(np.column_stack([table, weighed.checks_input(rows, names)])), "checks": names,
                 "networks": [[MultiViewCNN().state_dict()], [MultiViewCNN().state_dict()]], "limit": 0.4,
                 "combine": LogisticRegression().fit(np.random.default_rng(1).normal(size=(N, 2)), y)}, tmp_path / weighed.FILE)
    np.savez(tmp_path / "feature_scaling.npz", mean=np.zeros(N_FEATURES), std=np.ones(N_FEATURES))
    monkeypatch.setattr(weighed, "ImageModel", NoImages)
    model = weighed.load(tmp_path, tmp_path)
    together = model.score(rows, views, features, dips, [None] * N)
    alone = [model.score(rows.iloc[[i]], views[[i]], features[[i]], [dips[i]], [None])[0] for i in range(N)]
    assert ((together > 0) & (together < 1)).all()
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_hunt_lets_the_model_decide_unless_a_strict_rule_failed():
    class Model:
        limit = 0.4

        def score_signals(self, rows, paths, images, workers):
            assert list(rows["rank"]) == [0, 1, 0]
            return pd.Series({0: 0.9, 1: 0.1})

    df = pd.DataFrame({"tic": [1, 1, 2, 3], "failed": ["odd_even_equal", "", "", "not_too_short"], "passed": [False, True, True, False],
                       "t0": 1.0, "dur_h": 2.0, "star_radius": 1.0, "star_teff": 5000.0})
    out = run_tess_hunt().judge(df, {}, {}, Model())
    assert list(out["passed"]) == [True, False, True, False]  # the third could not be scored and keeps its verdict
