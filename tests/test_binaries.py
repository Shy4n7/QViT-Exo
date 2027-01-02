import numpy as np
import pandas as pd

from tess_hunt import binaries
from tess_hunt.binaries import COLUMNS, RULED_OUT, STRONG, WORTH_A_LOOK, add_lists, fetch_gaia, known_eclipsing, signs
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


NO_DOUBLE_STARS = pd.DataFrame(columns=["target", "distance", "name", "period"])


def test_known_double_stars_and_dips_that_do_not_repeat_are_ruled_out(monkeypatch):
    index = pd.DataFrame({"target": [1, 2, 3, 4], "_r": [0.5, 40.0, 40.0, 0.5], "Name": ["A", "B", "C", "D"], "Period": [9.0, 4.0, 5.3, 2.0], "Type": ["EA", "EW", "EA", "EP"]})
    monkeypatch.setattr(binaries, "cone_search", lambda *args: index)
    monkeypatch.setattr(binaries, "fetch_gaia", lambda stars: pd.DataFrame([QUIET] * 6, index=range(1, 7)))
    candidates = pd.DataFrame({"tic": range(1, 7), "ra": 0.0, "dec": 0.0, "period": 2.0, "model_prob": 0.9, "repeats": [None, None, None, True, False, None]})
    marked = add_lists(candidates).set_index("tic")
    assert marked.loc[[1, 2, 5], "list"].tolist() == [RULED_OUT] * 3  # same star, neighbour with twice the period, no repeat
    assert marked.loc[[3, 4, 6], "list"].tolist() == [STRONG] * 3  # a neighbour with another period, a planet, nothing known
    assert marked["known_double_star"].sort_index().tolist() == ["A", "B", "no", "no", "no", "no"]


def test_lists(monkeypatch, tmp_path):
    candidates = pd.DataFrame({"tic": [1, 2, 3, 4, 5], "ra": 0.0, "dec": 0.0, "period": 2.0, "model_prob": [0.9, 0.3, 0.9, np.nan, 0.9]})
    gaia = pd.DataFrame([QUIET, QUIET, {**QUIET, "ruwe": 9.0}, QUIET], index=[1, 2, 3, 4])  # star 5 is missing
    monkeypatch.setattr(binaries, "fetch_gaia", lambda stars: gaia)
    monkeypatch.setattr(binaries, "fetch_eclipsing", lambda stars: NO_DOUBLE_STARS)
    marked = add_lists(candidates)
    assert marked["list"].tolist() == [STRONG] + [WORTH_A_LOOK] * 4
    assert marked["double_star_signs"].tolist() == ["none seen", "none seen", "wobble", "none seen", None]
    row = {"pool": "p", "sector": 1, "t0": 1.0, "dur_h": 1.0, "depth_ppm": 900.0, "snr": 9.0, "score": 0.5, "neighbour_ruled_out": None}
    text = write_summary(tmp_path, [], {}, [{**row, **r} for r in marked.to_dict("records")]).read_text()
    assert "| strong | 1 |" in text and "| wobble |" in text and "| unknown | unknown | no | unknown |" in text

    def offline(stars):
        raise OSError("offline")
    monkeypatch.setattr(binaries, "fetch_gaia", offline)
    assert add_lists(candidates)["list"].tolist() == [WORTH_A_LOOK] * 5


def test_a_neighbour_with_two_thirds_of_the_period_explains_the_dips():
    neighbour = pd.DataFrame({"target": [520613217], "distance": [44.43], "name": ["Gaia DR3 5233484243656239488"], "period": [0.341106]})
    for period in (0.511866, 0.511799):
        assert known_eclipsing(pd.Series({"tic": 520613217, "period": period}), neighbour) == "Gaia DR3 5233484243656239488"
    assert known_eclipsing(pd.Series({"tic": 520613217, "period": 0.45}), neighbour) == ""


def test_a_signal_that_mostly_vanishes_in_other_sectors_is_not_strong(monkeypatch):
    monkeypatch.setattr(binaries, "fetch_gaia", lambda stars: pd.DataFrame([QUIET] * 5, index=range(1, 6)))
    monkeypatch.setattr(binaries, "fetch_eclipsing", lambda stars: NO_DOUBLE_STARS)
    # star 3 is shallower but clearly there, star 4 has no other sectors
    candidates = pd.DataFrame({"tic": range(1, 6), "ra": 0.0, "dec": 0.0, "period": 2.0, "model_prob": 0.9,
                               "repeats": [None, None, True, None, True], "depth_kept": [0.06, 0.48, 0.3, None, 0.9]})
    assert add_lists(candidates).set_index("tic")["list"].sort_index().tolist() == [WORTH_A_LOOK, WORTH_A_LOOK, STRONG, STRONG, STRONG]
