import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_tess_hunt import apply_models


def test_model_only_removes_signals_it_scored_low():
    df = pd.DataFrame({"tic": [1, 2, 3, 4], "passed": [True, True, True, False]})
    scores = pd.DataFrame({"trees_cnn": [0.9, 0.1, 0.9]}, index=[0, 1, 3])
    out = apply_models(df, scores, "trees_cnn", 0.2)
    assert out["passed"].tolist() == [True, False, True, False]
    assert out["model_prob"].isna().tolist() == [False, False, True, False]
    assert df["passed"].tolist() == [True, True, True, False]
