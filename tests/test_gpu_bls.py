import numpy as np
import pytest
from astropy.timeseries import BoxLeastSquares

from tess_hunt import detect, gpu_bls


@pytest.fixture
def light_curve():
    rng = np.random.default_rng(0)
    time = np.sort(np.concatenate([rng.uniform(1500, 1527, 800), rng.uniform(1700, 1727, 800)]))
    flux = 1 + 3e-4 * rng.standard_normal(len(time))
    flux[(time - 1501) % 3.7 < 0.12] -= 6e-4
    return time, flux


@pytest.mark.parametrize("batch", [100_000, 32_000_000])
@pytest.mark.parametrize("oversample", [4, 10])
def test_same_result_as_astropy(monkeypatch, light_curve, batch, oversample):
    monkeypatch.setattr(gpu_bls, "BATCH_ELEMENTS", batch)
    monkeypatch.setitem(gpu_bls._state, "device", "cpu")
    time, flux = light_curve
    periods = np.append(np.geomspace(0.5, 20, 150), 3.7)
    expected = BoxLeastSquares(time, flux, np.full_like(flux, 3e-4)).power(
        periods, detect.DURATIONS_D, objective="likelihood", oversample=oversample)
    got = gpu_bls.power(time, flux, 3e-4, periods, detect.DURATIONS_D, oversample)
    assert np.allclose(got.power, expected.power, rtol=1e-4)
    best = int(np.argmax(expected.power))
    assert np.argmax(got.power) == best
    assert got.duration[best] == pytest.approx(expected.duration[best])
    assert got.transit_time[best] == pytest.approx(expected.transit_time[best])


def test_search_uses_it_only_when_asked(monkeypatch, light_curve):
    time, flux = light_curve
    near = np.abs((time - 1501 + 1.85) % 3.7 - 1.85) < 0.3
    time, flux = time[~near | (time < 1503) | (time > 1725)], flux[~near | (time < 1503) | (time > 1725)]  # two transits: many periods tie
    before = detect.bls_search(time, flux, 3e-4, n_periods=300)[0]
    monkeypatch.setitem(gpu_bls._state, "device", None)
    gpu_bls.use_gpu(device="cpu")
    after = detect.bls_search(time, flux, 3e-4, n_periods=300)[0]
    assert (after.period, after.t0, after.duration) == (before.period, before.t0, before.duration)
