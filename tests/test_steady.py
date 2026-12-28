import numpy as np
import pytest

from tess_hunt.steady import steady_check, steady_checks

PERIOD, EPOCH, DURATION, DEPTH = 11.3, 3.1, 0.15, 1e-3


def light(depths=None, flicker=0.0, noise=3e-4):
    rng = np.random.default_rng(0)
    time = np.arange(0, 110, 0.0204)
    event = np.round((time - EPOCH) / PERIOD).astype(int)
    inside = np.abs(time - EPOCH - event * PERIOD) < DURATION / 2
    depths = np.full(20, DEPTH) if depths is None else depths
    wobble = np.interp(time, np.arange(0, 111, 0.15), rng.normal(0, 1, 740))
    return time, 1 + flicker * wobble + rng.normal(0, noise, time.size) - np.where(inside, depths[event], 0)


def verdicts(*data):
    return {k: bool(v[0]) for k, v in steady_checks(steady_check(*data, PERIOD, EPOCH, DURATION)).items()}


def test_a_planet_passes():
    result = steady_check(*light(), PERIOD, EPOCH, DURATION)
    assert result["dips"] == 10 and result["strength"] > 15 and result["unevenness"] < 2
    assert verdicts(*light()) == {"stands_out": True, "even_dips": True}


def test_a_flickering_star_does_not_stand_out():
    assert not verdicts(*light(flicker=3e-3))["stands_out"]


def test_dips_of_different_depths_are_uneven():
    depths = np.where(np.arange(20) == 4, 8 * DEPTH, DEPTH)
    assert not verdicts(*light(depths))["even_dips"]


@pytest.mark.parametrize("period", [80.0, 500.0])
def test_a_signal_with_too_few_dips_is_left_to_the_others(period):
    time, flux = light()
    assert all(ok for ok, *_ in steady_checks(steady_check(time, flux, period, 50.0, DURATION)).values())
