import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from tess_hunt import neighbours
from tess_hunt.neighbours import add_neighbour_check, deepest_neighbour_dip
from tess_hunt.report import write_summary


def field(*stars):
    return pd.DataFrame([{"target": 1, "neighbour": n, "distance": d, "tmag": m} for n, d, m in stars])


def test_dip_depends_on_brightness_and_distance():
    assert np.isclose(deepest_neighbour_dip(1, field((1, 0, 10.0), (2, 10, 15.0))), 0.01)
    assert deepest_neighbour_dip(1, field((1, 0, 10.0), (2, 60, 15.0))) < 0.001
    assert deepest_neighbour_dip(1, field((1, 0, 10.0))) == 0
    assert np.isnan(deepest_neighbour_dip(1, field((2, 10, 15.0))))


def test_check_marks_candidates_and_survives_no_network(monkeypatch, tmp_path):
    signals = pd.DataFrame({"tic": [1, 1], "ra": 0.0, "dec": 0.0, "depth_ppm": [20000.0, 5000.0]})
    monkeypatch.setattr(neighbours, "fetch_neighbours", lambda s: field((1, 0, 10.0), (2, 10, 15.0)))
    assert add_neighbour_check(signals)["neighbour_ruled_out"].tolist() == [True, False]

    def offline(stars):
        raise OSError("offline")
    monkeypatch.setattr(neighbours, "fetch_neighbours", offline)
    unknown = add_neighbour_check(signals)
    assert unknown["neighbour_ruled_out"].tolist() == [None, None]
    row = {"pool": "p", "sector": 1, "period": 1.0, "t0": 1.0, "dur_h": 1.0, "snr": 9.0, "score": 0.5}
    records = [{**row, **r} for r in unknown.to_dict("records")]
    assert "| unknown |" in write_summary(tmp_path, records, {}, records).read_text()


@pytest.fixture
def servers(monkeypatch):
    """Three servers; the ones in the returned set are broken. asked lists every request."""
    from astroquery.vizier import VizierClass

    broken, asked = set(), []

    def query_region(self, centres, radius, catalog):
        asked.append(self.VIZIER_SERVER)
        if self.VIZIER_SERVER in broken:
            raise OSError("Exceeded 30 redirects.")
        return [Table({"_q": [1]})]

    monkeypatch.setattr(VizierClass, "query_region", query_region)
    monkeypatch.setattr(neighbours, "SERVERS", ("a", "b", "c"))
    monkeypatch.setattr(neighbours, "_answered", None)
    monkeypatch.setattr(neighbours.clock, "sleep", lambda seconds: None)
    return broken, asked


STARS = pd.DataFrame({"tic": [7], "ra": [1.0], "dec": [2.0]})


def test_the_next_server_is_asked_if_one_is_broken(servers):
    broken, asked = servers
    broken |= {"a", "b"}
    assert neighbours.cone_search(STARS, "x", [], 4.0)["target"].tolist() == [7]
    assert asked == ["a", "b", "c"]


def test_the_server_that_answered_is_asked_first_the_next_time(servers):
    broken, asked = servers
    broken |= {"a", "b"}
    neighbours.cone_search(STARS, "x", [], 4.0)
    asked.clear()
    neighbours.cone_search(STARS, "x", [], 4.0)
    assert asked == ["c"]


def test_every_server_gets_several_tries_before_the_check_is_given_up(servers):
    broken, asked = servers
    broken |= {"a", "b", "c"}
    with pytest.raises(OSError):
        neighbours.cone_search(STARS, "x", [], 4.0)
    assert asked == ["a", "b", "c"] * neighbours.ATTEMPTS
