import numpy as np

from tess_hunt import repeat
from tess_hunt.repeat import repeat_check, repeats, unused_sectors, with_qlp

PERIOD, EPOCH, DURATION = 5.3, 3.0, 0.15


def sector(start, seed, depth=0.0, glitch=None):
    rng = np.random.default_rng(seed)
    time = np.arange(start, start + 27, 10 / 1440)
    flux = 1 + rng.normal(0, 6e-4, time.size)
    phase = (time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2
    dips = np.abs(phase) < DURATION / 2
    flux[dips] -= depth
    if glitch is not None:
        flux[dips & (np.round((time - EPOCH) / PERIOD) == glitch)] -= 0.04
    return time, flux, np.zeros(time.size, int)


def check(new):
    return repeat_check([sector(0, 1, 1.5e-3), sector(27, 2, 1.5e-3)], new, PERIOD, EPOCH, DURATION)


def test_a_planet_repeats_and_noise_or_a_single_glitch_does_not():
    assert repeats(check([sector(200, 3, 1.5e-3), sector(700, 4, 1.5e-3)])) is True
    assert repeats(check([sector(200, 3), sector(700, 4)])) is False
    glitch = np.round((210 - EPOCH) / PERIOD)
    assert repeats(check([sector(200, 3, glitch=glitch), sector(700, 4)])) is False


def test_no_answer_when_the_new_sectors_are_too_weak():
    assert repeats({"expected_signal": 3.0, "depth_kept": 0.0, "new_signal": 0.0}) is None
    assert repeats({"expected_signal": float("nan"), "depth_kept": float("nan"), "new_signal": float("nan")}) is None
    assert repeats({"expected_signal": 5.5, "depth_kept": 0.2, "new_signal": 1.1}) is False
    assert repeats({"expected_signal": 30.0, "depth_kept": 0.3, "new_signal": 9.0}) is True


def test_every_unused_sector_is_taken():
    rows = [(7, s, f"p{s}") for s in (*range(1, 15), 80, 1751)] + [(8, 4, "other")]
    assert sorted(unused_sectors(rows, 7, {3, 12})) == [1, 2, *range(4, 12), 13, 14, 80]


def test_qlp_only_fills_missing_sectors(monkeypatch):
    monkeypatch.setattr(repeat, "products", lambda stars, author: [(7, 1, "qlp1"), (7, 90, "qlp90")])
    assert with_qlp([(7, 1, "spoc1")], [7]) == [(7, 1, "spoc1"), (7, 90, "qlp90")]
