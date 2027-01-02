from types import SimpleNamespace

import numpy as np
import pandas as pd

from tess_hunt import catalogs, mast_fast
from tess_hunt.mast_fast import choose, spoc_sectors, stars_from_lists, tic_stars

LINE = ("curl -f --output 's{s:04d}/x_lc.fits' 'https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/tess-spoc/s{s:04d}/"
        "hlsp_tess-spoc_tess_phot_{t:016d}-s{s:04d}_tess_v1_lc.fits'\n")
KNOWN = SimpleNamespace(is_known=lambda tic: tic % 10 == 0)


def fake_get(url, Range=None):
    if Range is None:
        return SimpleNamespace(text="".join(f'<a href="hlsp_tess-spoc_tess_phot_s{s:04d}_tess_v1_dl-lc.sh">' for s in (1, 2, 1751)))
    sector = int(url.split("_s")[-1][:4])
    text = "#!/bin/sh\n" + "".join(LINE.format(s=sector, t=1000 * sector + i) for i in range(400))
    first, last = map(int, Range.removeprefix("bytes=").split("-"))
    return SimpleNamespace(text=text[first:last + 1], headers={"Content-Range": f"bytes {first}-{last}/{len(text)}"})


def fake_tic(catalog, ID):
    table = pd.DataFrame({"ID": ID, "objType": "STAR", "lumclass": "DWARF", "ra": 1.0, "dec": 2.0,
                          "Tmag": [20.0 if int(t) % 10 == 1 else 11.0 for t in ID]})
    return SimpleNamespace(to_pandas=lambda: table)


def test_as_many_stars_as_asked_for_are_picked_from_the_lists(monkeypatch):
    from astroquery.mast import Catalogs

    monkeypatch.setattr(mast_fast, "_get", fake_get)
    monkeypatch.setattr(Catalogs, "query_criteria", fake_tic)
    assert spoc_sectors() == [1, 2]
    stars = stars_from_lists("recent", [1, 2], 300, KNOWN, np.random.default_rng(0))
    tics = {s["tic"] for s in stars}
    assert len(stars) == len(tics) == 300
    assert not {t % 10 for t in tics} & {0, 1}  # known objects and faint stars are left out
    assert {s["sector"] for s in stars} == {1, 2}
    assert all(f"{s['tic']:016d}-s{s['sector']:04d}" in s["url"] and s["url"].startswith("mast:") for s in stars)


def test_deep_pool_takes_small_stars_with_many_sectors(monkeypatch):
    from astroquery.mast import Catalogs

    def tic_with_sizes(catalog, ID):
        table = fake_tic(catalog, ID).to_pandas()
        return SimpleNamespace(to_pandas=lambda: table.assign(rad=[5.0 if int(t) % 10 == 2 else 1.0 for t in ID]))

    def sectors(stars, author):
        return [(t, s, "lc.fits") for t in stars for s in (*range(1, 24 if t % 10 == 3 else 25), 1751)]

    monkeypatch.setattr(mast_fast, "_get", fake_get)
    monkeypatch.setattr(mast_fast, "products", sectors)
    monkeypatch.setattr(Catalogs, "query_criteria", tic_with_sizes)
    stars = stars_from_lists("deep", [1, 2], 100, KNOWN, np.random.default_rng(0))
    assert len(stars) == 100
    assert not {s["tic"] % 10 for s in stars} & {0, 1, 2, 3}  # known, faint, too large, too few sectors


def test_choose_takes_the_newest_light_curve():
    rows = [(1, 5, "a.fits"), (1, 9, "b.fits"), (1, 1751, "multi.fits"), (2, 3, "c.txt"), (3, 4, "d.fits")]
    assert choose({1: {"tic": 1}, 2: {"tic": 2}}, rows, 5, np.random.default_rng(0)) == [{"tic": 1, "sector": 9, "url": "b.fits"}]


def test_stars_of_earlier_hunts_count_as_known(monkeypatch, tmp_path):
    monkeypatch.setattr(catalogs, "_get", lambda url, path: pd.DataFrame({"TIC ID": [5], "ra": [1.0], "dec": [2.0]}))
    files = [tmp_path / "a.csv", tmp_path / "b.csv"]
    for tic, path in zip((7, 8), files):
        pd.DataFrame({"tic": [tic], "tmag": [10.0]}).to_csv(path, index=False)
    known = catalogs.KnownObjects(tmp_path, files)
    assert [known.is_known(t) for t in (5, 7, 8, 9)] == [True, True, True, False]
    assert not catalogs.KnownObjects(tmp_path).is_known(7)


def test_a_star_without_a_listed_size_gets_one_from_its_brightness_and_distance():
    # a giant, the Sun at 10 parsec, a star without a distance
    table = pd.DataFrame({"ID": [1, 2, 3], "objType": "STAR", "lumclass": None, "ra": 1.0, "dec": 2.0, "Tmag": 11.0, "rad": np.nan,
                          "Vmag": [12.0, 4.81, 12.0], "Kmag": [9.35, 3.27, 9.0], "d": [1400.0, 10.0, np.nan]})
    sizes = {tic: star["radius"] for tic, star in tic_stars(table, "recent", KNOWN).items()}
    assert 9 < sizes[1] < 13
    assert abs(sizes[2] - 1) < 0.1
    assert sizes[3] is None


def test_a_listed_size_is_kept():
    table = pd.DataFrame({"ID": [1], "objType": "STAR", "lumclass": None, "ra": 1.0, "dec": 2.0, "Tmag": 11.0, "rad": 0.7,
                          "Vmag": 12.0, "Kmag": 9.35, "d": 1400.0})
    assert tic_stars(table, "recent", KNOWN)[1]["radius"] == 0.7
