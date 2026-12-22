import numpy as np
import pytest

from tess_hunt.pixels import CUTOUT, PSF_SIGMA, locate

PERIOD, T0, DURATION = 3.0, 1.0, 0.12
TARGET = (7.2, 6.9)


def scene(dimming_star, depth):
    rng = np.random.default_rng(0)
    time = np.arange(0, 27, 0.0208)
    ys, xs = np.mgrid[:CUTOUT, :CUTOUT]
    dip = np.abs((time - T0 + PERIOD / 2) % PERIOD - PERIOD / 2) < DURATION / 2
    cube = 100 + 20 * np.sin(time / 5)[:, None, None] + rng.normal(0, 1, (len(time), CUTOUT, CUTOUT))
    for star, (x, y) in {"target": TARGET, "neighbour": (10.0, 8.5)}.items():
        light = 1000 * np.exp(-0.5 * ((xs - x) ** 2 + (ys - y) ** 2) / PSF_SIGMA ** 2)
        cube += light * (1 - depth * dip * (star == dimming_star))[:, None, None]
    return time, cube


@pytest.mark.parametrize("star, depth, verdict", [
    ("target", 0.02, "on_target"), ("neighbour", 0.02, "off_target"), ("target", 0.0, "unclear")])
def test_the_dip_is_traced_to_the_star_that_dims(star, depth, verdict):
    assert locate(*scene(star, depth), TARGET, PERIOD, T0, DURATION)["verdict"] == verdict


def test_one_unrelated_eclipse_during_a_transit_does_not_blame_the_neighbour():
    time, cube = scene("target", 0.005)
    ys, xs = np.mgrid[:CUTOUT, :CUTOUT]
    eclipse = np.abs(time - (T0 + 2 * PERIOD)) < DURATION
    cube -= 400 * eclipse[:, None, None] * np.exp(-0.5 * ((xs - 10.0) ** 2 + (ys - 8.5) ** 2) / PSF_SIGMA ** 2)
    assert locate(time, cube, TARGET, PERIOD, T0, DURATION)["verdict"] == "on_target"
