"""Do the dips stand out from the star's own changes, and are they alike?

Every dip is compared with stretches of the same length in the days around it,
flattened in the same way. A star that flickers shows "dips" at any time, so
its signals do not stand out. The dips of a planet all have the same depth.
"""
from __future__ import annotations

import numpy as np

from .detect import transit_mask

WINDOW = 0.75  # days, as in detect.flatten
DAYS_AROUND, STEP = 4.0, 0.2
MIN_CONTROLS = 8
# Set on 26 deep stars with 520 artificial planets, before the test on other stars: 98% of the recovered planets pass both.
MIN_STRENGTH, MAX_UNEVENNESS = 4.0, 3.0
DEPTH_TOLERANCE = 0.1  # fraction of the depth: other light in the aperture differs between sectors


def steady_checks(result: dict) -> dict:
    """In the form of vet.vet. A signal with too few dips to tell passes."""
    return {"stands_out": (not result["strength"] < MIN_STRENGTH, round(result["strength"], 1), "hard"),
            "even_dips": (not result["unevenness"] > MAX_UNEVENNESS, round(result["unevenness"], 1), "hard")}


def _depth(time, flux, centre, duration, blocked):
    """Mean depth below a curve through the light on both sides, or NaN if too little of it was observed."""
    lo, hi = np.searchsorted(time, [centre - (WINDOW + duration) / 2, centre + (WINDOW + duration) / 2])
    x, y = time[lo:hi] - centre, flux[lo:hi]
    inside, outside = np.abs(x) < duration / 2, (np.abs(x) > duration) & ~blocked[lo:hi]
    step = np.median(np.diff(time[lo:hi])) if hi - lo > 2 else np.inf
    if inside.sum() < max(2, 0.6 * duration / step) or min((outside & (x < 0)).sum(), (outside & (x > 0)).sum()) < 5:
        return np.nan
    fit = np.polyfit(x[outside], y[outside], 2)
    return float(np.mean(1 - y[inside] / np.polyval(fit, x[inside])))


def steady_check(time, flux, period: float, epoch: float, duration: float) -> dict:
    """time, flux: a clean light curve, scaled to 1 but not flattened.

    strength: the mean depth divided by its error, which comes from the stretches around each dip.
    unevenness: about 1 if the dips differ only as much as those stretches do.
    """
    blocked = transit_mask(time, period, epoch, duration, pad=2.0)
    shifts = np.arange(-DAYS_AROUND, DAYS_AROUND + STEP / 2, STEP)
    shifts = shifts[np.abs(shifts) > 2 * duration]
    depths, errors = [], []
    for n in range(int(np.ceil((time[0] - epoch) / period)), int((time[-1] - epoch) / period) + 1):
        centre = epoch + n * period
        depth = _depth(time, flux, centre, duration, blocked)
        if np.isnan(depth):
            continue
        away = [c for c in centre + shifts if abs((c - epoch + period / 2) % period - period / 2) > 1.5 * duration]
        controls = np.array([_depth(time, flux, c, duration, blocked) for c in away])
        controls = controls[np.isfinite(controls)]
        if controls.size < MIN_CONTROLS:
            continue
        depths.append(depth - np.median(controls))
        errors.append(np.diff(np.percentile(controls, [16, 84]))[0] / 2)
    if len(depths) < 2:
        return {"dips": len(depths), "strength": np.nan, "unevenness": np.nan}
    depths, errors = np.array(depths), np.array(errors)
    mean = np.average(depths, weights=errors**-2)
    allowed = np.hypot(errors, DEPTH_TOLERANCE * mean)
    return {"dips": len(depths), "strength": float(mean * np.sqrt(np.sum(errors**-2))),
            "unevenness": float(np.sum(((depths - mean) / allowed) ** 2) / (len(depths) - 1))}
