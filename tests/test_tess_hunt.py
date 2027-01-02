"""Injection tests for the TESS hunt pipeline (no network needed)."""
import numpy as np
import pytest

from tess_hunt.detect import Signal, refit
from tess_hunt.pipeline import process
from tess_hunt.vet import vet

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


def test_deep_planet_with_nearly_equal_transits_passes():
    t, f = sector(6, noise=200e-6)
    f = f - box(t, 3.71, 1.3, 2.6 / 24, 10500e-6, every=2) - box(t, 3.71, 1.3, 2.6 / 24, 10000e-6, every=2, offset=1)
    r = best(process(STAR, t, f))
    assert r["chk_odd_even_equal"] > 3
    assert r["passed"], r["failed"]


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


def test_a_small_dip_on_a_giant_star_is_not_a_planet():
    # 0.25% of a star of 10.8 solar radii is an object of more than 5 Jupiter radii
    t, f = sector(6)
    f = f - box(t, 6.3, 1.1, 5.4 / 24, 2500e-6)
    failed = best(process(dict(STAR, radius=10.8), t, f), period=6.3)["failed"].split(";")
    assert {"rp<2RJ", "rp<3RJ"} <= set(failed)


def test_a_puffy_planet_stays_below_the_strict_size_limit():
    t, f = sector(6)
    f = f - box(t, 2.49, 1.1, 3 / 24, 23000e-6)
    r = best(process(dict(STAR, radius=1.6), t, f))
    failed = r["failed"].split(";")
    assert abs(r["period"] - 2.49) < 0.02
    assert "rp<2RJ" in failed and "rp<3RJ" not in failed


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


def test_dip_far_too_short_for_its_orbit_rejected():
    # a planet needs about 4.8 h to cross this star in a 9.3-day orbit
    t, f = sector(8)
    f = f - box(t, 9.3, 2.0, 0.8 / 24, 6000e-6)
    star = dict(STAR, radius=1.3, mass=1.1)
    r = best(process(star, t, f), period=9.3)
    assert r["failed"] == "not_too_short"
    assert best(process(dict(star, radius=None), t, f), period=9.3)["passed"]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_a_smooth_wave_found_at_a_multiple_of_its_period_is_rejected(n):
    # the search starts at 0.5 days, so it finds faster waves at two, three or four times their period
    t = sector(9)[0]
    f = 1 + 400e-6 * np.sin(2 * np.pi * t / (0.51 / n)) + np.random.default_rng(9).normal(0, 300e-6, t.size)
    flat = f / np.median(f)
    found = Signal(0.51, t[0] + 0.75 * 0.51 / n, 0.06, 0, 0, 0, 20.0)
    sig, flat = refit(t, flat, found, 300e-6)
    checks = vet(sig, t, flat)[1]
    assert checks["not_sinusoid"][0]  # the check at the found period alone misses it
    assert not checks["not_short_wave"][0]


def test_a_planet_close_to_its_star_is_not_a_wave():
    t = sector(10)[0]
    f = 1 - box(t, 0.6, 0.3, 1.5 / 24, 600e-6) + np.random.default_rng(10).normal(0, 300e-6, t.size)
    sig, flat = refit(t, f, Signal(0.6, t[0] + (0.3 - t[0]) % 0.6, 1.5 / 24, 0, 0, 0, 20.0), 300e-6)
    assert vet(sig, t, flat)[1]["not_short_wave"][0]


def test_qvit_scorer_runs_and_reads_planet_class(tmp_path):
    torch = pytest.importorskip("torch")
    from src.data.views import N_FEATURES
    from src.models.vit_model import ExoplanetViT
    from tess_hunt.score import QViTScorer

    model = ExoplanetViT(pretrained=False, regression_head=False, aux_dim=N_FEATURES, in_chans=4)
    torch.nn.init.zeros_(model.class_head.weight)
    model.class_head.bias.data = torch.tensor([0.0, 5.0])
    torch.save(model.state_dict(), tmp_path / "model.pt")
    np.savez(tmp_path / "feature_scaling.npz", mean=np.zeros(N_FEATURES, np.float32), std=np.ones(N_FEATURES, np.float32))
    time = np.arange(0, 27, 0.0204)
    flux = 1 + np.random.default_rng(0).normal(0, 1e-4, time.size)
    flux[np.abs((time - 2 + 2) % 4 - 2) < 0.06] -= 1e-3
    assert QViTScorer(tmp_path / "model.pt", "classical")(time, flux, 4.0, 2.0, 0.12) > 0.99


def test_interrupted_save_leaves_no_file(tmp_path, monkeypatch):
    from tess_hunt import catalogs

    def power_cut(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(catalogs.os, "replace", power_cut)
    with pytest.raises(KeyboardInterrupt):
        catalogs.write_atomic(tmp_path / "star.fits", b"half")
    assert list(tmp_path.iterdir()) == []


def test_known_planet_lists_refresh_daily_and_survive_an_outage(tmp_path, monkeypatch):
    import io
    import os
    from tess_hunt import catalogs

    path = tmp_path / "toi.csv"
    path.write_text("TOI\n1\n")
    monkeypatch.setattr(catalogs.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"TOI\n1\n2\n"))
    assert len(catalogs._get("url", path)) == 1
    os.utime(path, (0, 0))
    assert len(catalogs._get("url", path)) == 2
    os.utime(path, (0, 0))

    def offline(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(catalogs.urllib.request, "urlopen", offline)
    assert len(catalogs._get("url", path)) == 2
