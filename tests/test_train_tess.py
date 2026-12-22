import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_tess import assign_splits


def test_test_stars_stay_and_close_neighbours_never_reach_training():
    n = 200
    df = pd.DataFrame({"tic": np.arange(n), "label": np.arange(n) % 2, "ra": np.linspace(0, 300, n), "dec": 0.0})
    df.loc[100, ["ra", "dec"]] = [df.loc[0, "ra"], 0.01]
    out = assign_splits(df, test_per_class=20, seed=0)
    assert set(out.loc[out["split"] == "test", "tic"]) == set(range(40))
    assert 100 not in set(out["tic"])
    assert len(out) == n - 1
    assert set(out["split"]) == {"train", "val", "cal", "test"}
