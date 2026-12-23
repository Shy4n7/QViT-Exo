import numpy as np

from tess_hunt import sectors
from tess_hunt.detect import Signal
from tess_hunt.mast_fast import with_more_sectors
from tess_hunt.pipeline import process
from tess_hunt.sectors import join_sectors, sector_for_pixels

STAR = dict(tic=1, radius=1.0, mass=1.0)
PERIOD, EPOCH, DURATION = 19.3, 5.0, 0.15


def one_sector(start, level, pixel, seed):
    rng = np.random.default_rng(seed)
    time = np.arange(start, start + 27, 10 / 1440)
    flux = 1 + rng.normal(0, 6e-4, time.size)
    flux[np.abs((time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2) < DURATION / 2] -= 4e-3
    centroid = tuple(pixel + rng.normal(0, 2e-3, time.size) for _ in range(2))
    return time, flux * level, np.zeros(time.size, int), centroid


def test_long_period_planet_is_found_across_distant_sectors():
    parts = [one_sector(0, 100.0, 50, 1), one_sector(27, 300.0, 900, 2), one_sector(700, 200.0, 400, 3)]
    time, flux, centroid, observed = join_sectors(parts)
    assert 78 < observed < 82
    rows = process(STAR, time, flux, None, centroid, max_period=observed / 2)
    row = max(rows, key=lambda r: r[0]["snr"])[0]
    assert abs(row["period"] - PERIOD) < 0.01
    assert row["passed"], row["failed"]


def test_many_sectors_do_not_search_very_long_orbits(monkeypatch):
    searched = []
    monkeypatch.setattr(sectors, "read_lc", lambda path, author: (*one_sector(27 * path, 1.0, 50, path), {"camera": 1, "ccd": 1, "radius": 1.0, "teff": 5000}))
    monkeypatch.setattr(sectors, "process", lambda *args, max_period: searched.append(max_period) or [])
    for n in (2, 6):
        sectors.search_star(STAR, dict(enumerate(range(n))))
    assert 26 < searched[0] < 28 and searched[1] == sectors.MAX_PERIOD


def test_pixel_check_uses_the_earliest_sector_with_enough_transits():
    sig = Signal(10.0, 5.0, 0.2, 0, 0, 0, 0)
    one, three, five = np.arange(6, 16, 0.02), np.arange(100, 126, 0.02), np.arange(200, 250, 0.02)
    assert sector_for_pixels({3: one, 9: three, 20: five}, sig) == 9
    assert sector_for_pixels({3: one}, sig) == 3


def test_nearest_sectors_are_added_without_repeating_the_picked_one():
    star = {"tic": 7, "sector": 20, "url": "p20.fits"}
    rows = [(7, s, f"p{s}.fits") for s in (1, 19, 20, 22, 60)] + [(7, 2069, "multi.fits"), (8, 21, "other.fits")]
    out = with_more_sectors([star], rows, 3)
    assert [s["file_sector"] for s in out] == [20, 19, 22]
    assert [s["url"] for s in with_more_sectors([star], [], 1)] == ["p20.fits"]
