"""Injection tests for the TESS hunt pipeline (no network needed)."""
import numpy as np
import pytest

from tess_hunt.pipeline import process

STAR = dict(tic=1, pool="test", sector=0, tmag=11.0, radius=1.0, mass=1.0)


def sector(seed, noise=600e-6):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 27.0, 10 / 1440)
    t = t[(t < 13.0) | (t > 14.2)]  # mid-sector downlink gap
    var = 2e-3 * np.sin(2 * np.pi * t / 5.3) + 1e-3 * np.sin(2 * np.pi * t / 1.9 + 1)
    return t, 1 + var + rng.normal(0, noise, t.size)


def box(t, P, t0, dur, depth, every=1, offset=0):
    n = np.floor((t - t0) / P + 0.5)
    ph = t - (t0 + n * P)
    m = (np.abs(ph) < dur / 2) & ((n + offset) % every == 0)
    return np.where(m, depth, 0.0)


def best(rows, period=None):
    """Highest-SNR signal, or the one nearest a known injected period."""
    if period is not None:
        return min(rows, key=lambda r: abs(r[0]["period"] - period))[0]
    return max(rows, key=lambda r: r[0]["snr"])[0]


def test_planet_recovered_and_passes():
    t, f = sector(1)
    f = f - box(t, 3.71, 1.3, 2.6 / 24, 2500e-6)
    r = best(process(STAR, t, f))
    assert abs(r["period"] - 3.71) < 0.02
    assert r["passed"], r["failed"]


def test_eb_odd_even_rejected():
    t, f = sector(2)
    f = f - box(t, 2.2, 0.7, 3 / 24, 9000e-6, every=2) - box(t, 2.2, 0.7, 3 / 24, 4000e-6, every=2, offset=1)
    r = best(process(STAR, t, f))
    assert not r["passed"]
    assert ("odd_even" in r["failed"]) or ("secondary" in r["failed"])


def test_eb_secondary_rejected():
    t, f = sector(3)
    f = f - box(t, 4.4, 1.0, 3 / 24, 8000e-6) - box(t, 4.4, 3.2, 3 / 24, 3000e-6)
    r = best(process(STAR, t, f))
    assert not r["passed"]
    assert "secondary" in r["failed"]


def test_noise_gives_no_candidate():
    t, f = sector(4)
    rows = process(STAR, t, f)
    assert not any(r[0]["passed"] for r in rows)


def test_background_eb_centroid_rejected():
    t, f = sector(5)
    sig = box(t, 3.1, 0.9, 2.5 / 24, 3000e-6)
    f = f - sig
    rng = np.random.default_rng(9)
    cx = 100 + rng.normal(0, 2e-3, t.size) + sig * 4.0  # centroid moves during dips
    cy = 200 + rng.normal(0, 2e-3, t.size)
    rows = process(STAR, t, f, centroid=(cx, cy))
    assert not any(x[0]["passed"] for x in rows)
    r = best(rows, period=3.1)
    assert not r["passed"]
    assert "centroid" in r["failed"]


def test_huge_planet_radius_rejected():
    t, f = sector(6)
    f = f - box(t, 3.5, 1.1, 3 / 24, 40000e-6)
    star = dict(STAR, radius=1.8)
    r = best(process(star, t, f))
    assert not r["passed"]
    assert "rp<2RJ" in r["failed"]


def test_small_planet_under_variability():
    t, f = sector(1)
    f = f - box(t, 6.3, 2.3, 3 / 24, 900e-6)
    r = best(process(STAR, t, f))
    assert abs(r["period"] - 6.3) < 0.03
    assert r["passed"], r["failed"]
    assert 650 < r["depth_ppm"] < 1150  # refit recovers most of the true depth


@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15, 16])
def test_more_noise_seeds_stay_clean(seed):
    t, f = sector(seed)
    assert not any(r[0]["passed"] for r in process(STAR, t, f))


def test_orbit_inside_big_star_rejected():
    # a 0.64-day signal on a 3.2 solar-radius star would put the orbit at the stellar surface
    t, f = sector(7)
    f = f - box(t, 0.64, 0.3, 1.2 / 24, 2000e-6)
    star = dict(STAR, radius=3.2, mass=1.5)
    r = best(process(star, t, f), period=0.64)
    assert not r["passed"]
    assert "orbit_outside_star" in r["failed"]
