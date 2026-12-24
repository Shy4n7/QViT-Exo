"""Folded views that show what the checks look for: odd and even dips, a second dip, a moving star, single dips.

The idea is ExoMiner's (Valizadegan et al. 2022, 2025): give the model the evidence, not only pass or fail.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from src.data.views import CLIP_SIGMA, LOCAL_BIN_WIDTH, LOCAL_HALF_WIDTH, binned_median, days_from_transit, flatten, make_views, robust_std

from .sectors import join_light_curves

BINS = 61
RIVER_ROWS = 24
CLIP = 4.0
MAX_SECOND_DIP_PLACES = 2000
VIEWS = ("all", "odd", "even", "second_dip", "half_orbit_later", "centroid_x", "centroid_y", "error")


class DipViews(NamedTuple):
    views: np.ndarray  # (len(VIEWS), BINS), in units of the dip's depth
    river: np.ndarray  # (RIVER_ROWS, BINS), one or a few transits per row
    rows_used: int


def _fold(dt, values, half_width, bin_width):
    if len(dt) <= 5:
        return np.zeros(BINS)
    return binned_median(dt, values, np.linspace(-half_width, half_width, BINS), bin_width)


def _strongest_other_dip(phase, flat, period, duration) -> float:
    best, place = -np.inf, period / 2
    for centre in np.arange(1.5 * duration, period - 1.5 * duration, 0.5 * duration)[:MAX_SECOND_DIP_PLACES]:
        inside = np.abs(phase - centre) < duration / 2
        if inside.sum() >= 3:
            strength = -flat[inside].mean() * np.sqrt(inside.sum())
            if strength > best:
                best, place = strength, centre
    return place


def make_dip_views(time, flux, cx, cy, sector_lengths, period, epoch, duration) -> DipViews:
    duration = min(duration, 0.5 * period)
    flat = flatten(time, flux, period, epoch, duration, sector_lengths)
    moves = [flatten(time, c, period, epoch, duration, sector_lengths, additive=True) for c in (cx, cy)]
    keep = flat < CLIP_SIGMA * max(robust_std(flat), 1e-9)
    time, flat, moves = time[keep], flat[keep], [m[keep] for m in moves]
    dt, number = days_from_transit(time, period, epoch), np.round((time - epoch) / period).astype(int)

    half_width = min(LOCAL_HALF_WIDTH * duration, 0.5 * period)
    shape = half_width, max(LOCAL_BIN_WIDTH * duration, 2 * half_width / BINS)
    centres = np.linspace(-half_width, half_width, BINS)
    outside = flat[np.abs(dt) > duration]
    noise = max(robust_std(outside), 1e-9) if len(outside) else 1e-6

    whole = _fold(dt, flat, *shape)
    depth = max(-np.median(whole[np.abs(centres) < duration / 4]), 2 * robust_std(whole), 1e-6)
    odd = number % 2 == 1
    phase = dt % period
    second = _strongest_other_dip(phase, flat, period, duration)
    dips = [whole, _fold(dt[odd], flat[odd], *shape), _fold(dt[~odd], flat[~odd], *shape),
            _fold((phase - second + period / 2) % period - period / 2, flat, *shape), _fold(phase - period / 2, flat, *shape)]
    folded_moves = [_fold(dt, m, *shape) for m in moves]
    points = np.array([(np.abs(dt - c) < shape[1] / 2).sum() for c in centres])
    views = np.stack([*(d / depth for d in dips), *(m / max(robust_std(m), 1e-9) / 3 for m in folded_moves),
                      noise / np.sqrt(np.maximum(points, 1)) / depth])

    near, seen = np.abs(dt) < half_width, np.unique(number[np.abs(dt) < min(half_width, duration / 2)])
    groups = np.array_split(seen, min(RIVER_ROWS, len(seen))) if len(seen) else []
    river = np.zeros((RIVER_ROWS, BINS))
    for row, group in enumerate(groups):
        part = near & np.isin(number, group)
        river[row] = _fold(dt[part], flat[part], *shape) / depth
    return DipViews(np.clip(views, -CLIP, CLIP).astype(np.float16), np.clip(river, -CLIP, CLIP).astype(np.float16), len(groups))


def dip_features(dip: DipViews) -> np.ndarray:
    """The same evidence as a few numbers, for the boosted trees."""
    middle = np.abs(np.linspace(-LOCAL_HALF_WIDTH, LOCAL_HALF_WIDTH, BINS)) < 0.4
    views, river = dip.views.astype(np.float32), dip.river.astype(np.float32)
    core = views[:, middle].mean(1)
    return np.array([*core[1:5], np.abs(views[1] - views[2])[middle].mean(), *np.abs(core[5:7]),
                     river[:, middle].mean(1).std(), dip.rows_used], np.float32)


def build_signal(job) -> tuple[np.ndarray, np.ndarray, DipViews] | None:
    """(views, features, dip views) of one signal; job is (signal, light curve paths)."""
    signal, paths = job
    curves = join_light_curves(paths)
    if curves is None:
        return None
    time, flux, cx, cy, lengths = curves
    ephemeris = signal["period"], signal["epoch"], signal["duration"]
    try:
        v = make_views(time, flux, *ephemeris, cx, cy, lengths, signal["radius"], signal["teff"])
        return v.views.astype(np.float16), v.features, make_dip_views(time, flux, cx, cy, lengths, *ephemeris)
    except ValueError:  # no usable data around the dip
        return None
