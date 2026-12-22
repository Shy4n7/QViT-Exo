"""The transit must survive all the way into the model inputs."""
import numpy as np
import pytest

from src.data.catalog import create_splits
from src.data.views import FEATURE_NAMES, GLOBAL_BINS, LOCAL_BINS, N_FEATURES, make_views

EPOCH = 5.0


def light_curve(period, duration, depth, noise, odd_depth=None, secondary=0.0, trend=0.0, seed=0):
    time = np.arange(0, 1400, 0.0204)
    time = time[(time % 90) > 1.5]
    flux = 1 + np.random.default_rng(seed).normal(0, noise, time.size)
    dt = (time - EPOCH + period / 2) % period - period / 2
    odd = np.round((time - EPOCH) / period).astype(int) % 2 == 1
    inside = np.abs(dt) < duration / 2
    flux[inside & ~odd] -= depth
    flux[inside & odd] -= depth if odd_depth is None else odd_depth
    flux[np.abs((dt % period) - period / 2) < duration / 2] -= secondary
    return time, flux * (1 + trend * np.sin(2 * np.pi * time / 12))


def feature(result, name):
    return result.features[FEATURE_NAMES.index(name)]


@pytest.mark.parametrize("period,duration", [(3, 0.1), (10, 0.125), (20, 0.17), (50, 0.25), (300, 0.4)])
@pytest.mark.parametrize("depth,noise", [(1e-3, 1e-4), (1e-2, 1e-4), (1e-3, 5e-4)])
def test_transit_reaches_every_input(period, duration, depth, noise):
    time, flux = light_curve(period, duration, depth, noise, trend=0.005)
    result = make_views(time, flux, period, EPOCH, duration)
    zoom = result.views[1, :LOCAL_BINS]
    x = np.linspace(-4, 4, LOCAL_BINS)
    assert np.median(zoom[np.abs(x) < 0.3]) == pytest.approx(-1, abs=0.3)
    assert abs(np.median(zoom[np.abs(x) > 1])) < 0.25
    assert 10 ** feature(result, "log_depth") == pytest.approx(depth, rel=0.25)
    image = result.image[0]
    assert image[32, 5] > 2 * np.median(image[5, 40:60][:10])


def test_shapes_and_purity():
    time, flux = light_curve(10, 0.125, 1e-3, 2e-4)
    before = flux.copy()
    result = make_views(time, flux, 10, EPOCH, 0.125)
    assert result.views.shape == (2, GLOBAL_BINS)
    assert result.image.shape == (4, 64, 64)
    assert result.features.shape == (N_FEATURES,)
    assert np.isfinite(result.features).all() and np.isfinite(result.image).all()
    np.testing.assert_array_equal(flux, before)


def test_eclipsing_binary_diagnostics_stand_out():
    planet = make_views(*light_curve(10, 0.125, 1e-3, 2e-4), 10, EPOCH, 0.125)
    odd_even = make_views(*light_curve(10, 0.125, 1e-3, 2e-4, odd_depth=5e-4), 10, EPOCH, 0.125)
    secondary = make_views(*light_curve(10, 0.125, 1e-3, 2e-4, secondary=5e-4), 10, EPOCH, 0.125)
    assert feature(odd_even, "odd_even_sigma") > feature(planet, "odd_even_sigma") + 1
    assert feature(secondary, "secondary_sigma") > feature(planet, "secondary_sigma") + 1


def test_centroid_shift_detected():
    time, flux = light_curve(10, 0.125, 1e-3, 2e-4)
    rng = np.random.default_rng(1)
    still = 100 + rng.normal(0, 1e-3, time.size)
    moving = still + 2e-3 * (np.abs((time - EPOCH + 5) % 10 - 5) < 0.0625)
    a = make_views(time, flux, 10, EPOCH, 0.125, cx=still, cy=still)
    b = make_views(time, flux, 10, EPOCH, 0.125, cx=moving, cy=still)
    assert feature(b, "centroid_sigma") > feature(a, "centroid_sigma") + 1


def test_no_transit_coverage_is_an_error():
    time, flux = light_curve(10, 0.125, 1e-3, 2e-4)
    early = time < 4
    with pytest.raises(ValueError):
        make_views(time[early], flux[early], 10, EPOCH, 0.125)


def test_no_star_in_two_splits(mock_koi_catalog):
    train, val, test = create_splits(mock_koi_catalog, {"test_size": 0.15, "val_size": 0.15, "random_seed": 42})
    stars = [set(d["kepid"]) for d in (train, val, test)]
    assert not (stars[0] & stars[1] or stars[0] & stars[2] or stars[1] & stars[2])


def test_planet_radius_uses_the_star_and_unknown_stars_count_as_sunlike():
    curve = light_curve(10, 0.125, 1e-2, 2e-4)
    at = FEATURE_NAMES.index("log_planet_radius")
    sun = make_views(*curve, 10, EPOCH, 0.125, star_radius=1.0, star_teff=5800).features
    unknown = make_views(*curve, 10, EPOCH, 0.125, star_radius=np.nan).features
    giant = make_views(*curve, 10, EPOCH, 0.125, star_radius=10.0, star_teff=4600).features
    np.testing.assert_array_equal(sun, unknown)
    assert 10 ** sun[at] == pytest.approx(10.9, rel=0.1)
    assert giant[at] - sun[at] == pytest.approx(1.0)
