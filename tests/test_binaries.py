import numpy as np
import pandas as pd

from tess_hunt import binaries
from tess_hunt.binaries import COLUMNS, STRONG, WORTH_A_LOOK, add_lists, fetch_gaia, signs
from tess_hunt.report import write_summary

QUIET = {"ruwe": 1.0, "non_single": 0, "rv_amplitude": 3.0, "rv_misfit": 0.5, "rv_constant_probability": 0.6, "rv_visits": 20, "rv_teff": 5500}
CHANGING = {"rv_amplitude": 60.0, "rv_misfit": 30.0, "rv_constant_probability": 0.0}


def test_signs():
    assert signs(pd.Series(QUIET)) == ""
    assert signs(pd.Series({**QUIET, "ruwe": 3.0, "non_single": 1})) == "wobble, listed as double"
    assert signs(pd.Series({**QUIET, **CHANGING})) == "changing velocity"
    assert signs(pd.Series({**QUIET, **CHANGING, "rv_visits": 4})) == ""
    assert signs(pd.Series({**dict.fromkeys(QUIET, np.nan), "ruwe": 1.1})) == ""


def test_a_star_without_velocities_can_be_checked(monkeypatch):
    table = pd.DataFrame({"target": [1, 2], "Gmag": [10.0, 11.0], **{c: pd.array([1, pd.NA], dtype="Int64") for c in COLUMNS}})
    monkeypatch.setattr(binaries, "cone_search", lambda *args: table)
    assert signs(fetch_gaia(pd.DataFrame()).loc[2]) == ""


def test_lists(monkeypatch, tmp_path):
    candidates = pd.DataFrame({"tic": [1, 2, 3, 4, 5], "ra": 0.0, "dec": 0.0, "model_prob": [0.9, 0.3, 0.9, np.nan, 0.9]})
    gaia = pd.DataFrame([QUIET, QUIET, {**QUIET, "ruwe": 9.0}, QUIET], index=[1, 2, 3, 4])  # star 5 is missing
    monkeypatch.setattr(binaries, "fetch_gaia", lambda stars: gaia)
    marked = add_lists(candidates)
    assert marked["list"].tolist() == [STRONG] + [WORTH_A_LOOK] * 4
    assert marked["double_star_signs"].tolist() == ["", "", "wobble", "", None]
    row = {"pool": "p", "sector": 1, "period": 1.0, "t0": 1.0, "dur_h": 1.0, "depth_ppm": 900.0, "snr": 9.0, "score": 0.5, "neighbour_ruled_out": None}
    text = write_summary(tmp_path, [], {}, [{**row, **r} for r in marked.to_dict("records")]).read_text()
    assert "| strong | 1 |" in text and "| wobble |" in text and "| unknown | unknown |" in text

    def offline(stars):
        raise OSError("offline")
    monkeypatch.setattr(binaries, "fetch_gaia", offline)
    assert add_lists(candidates)["list"].tolist() == [WORTH_A_LOOK] * 5
