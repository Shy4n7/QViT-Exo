import numpy as np

from tess_hunt.inject import exposed_transit, orbit_in_stellar_radii, transit_shape


def test_transit_depth_and_duration():
    time = np.arange(-0.5, 0.5, 0.0005)
    orbit = orbit_in_stellar_radii(4.0, 1.0)
    flux = transit_shape(time, period=4.0, t0=0.0, planet_ratio=0.05, orbit=orbit, impact=0.0)
    assert 0.0025 < 1 - flux.min() < 0.0035  # limb darkening makes the centre deeper than k^2 = 0.0025
    duration = np.ptp(time[flux < 1])
    assert np.isclose(duration, 4.0 / np.pi * np.arcsin(1.05 / orbit), rtol=0.01)
    behind = transit_shape(np.array([2.0]), period=4.0, t0=0.0, planet_ratio=0.05, orbit=orbit, impact=0.0)
    assert behind[0] == 1.0


def test_missed_star_and_long_exposure():
    time = np.arange(-0.5, 0.5, 0.02)
    planet = {"period": 4.0, "t0": 0.0, "planet_ratio": 0.05, "orbit": 9.0}
    assert (transit_shape(time, **planet, impact=1.2) == 1).all()
    sharp, smooth = transit_shape(time, **planet, impact=0.0), exposed_transit(time, **planet, impact=0.0)
    assert (smooth < 1).sum() >= (sharp < 1).sum()
    assert np.isclose((1 - smooth).sum(), (1 - sharp).sum(), rtol=0.05)
