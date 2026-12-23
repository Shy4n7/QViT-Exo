"""Detrending and Box Least Squares transit search."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.timeseries import BoxLeastSquares

from . import gpu_bls

DURATIONS_D = np.array([0.03, 0.05, 0.075, 0.1, 0.14, 0.2, 0.28])  # 0.7 h .. 6.7 h
# Coarser settings for spans of many sectors. Finer ones took four times longer and found no more planets.
LONG_SPAN_DURATION = 0.2  # days
LONG_SPAN_OVERSAMPLE = 4
TIE = 1e-5  # far above the rounding errors of the GPU search


@dataclass
class Signal:
    period: float
    t0: float
    duration: float
    depth: float
    depth_err: float
    snr: float
    sde: float
    stats: dict = field(repr=False, default_factory=dict)


def clean(time, flux, quality=None, extra=()):
    """Drop NaNs and flagged cadences, sort, normalise to median 1.

    `extra` arrays (e.g. centroids) are cut and sorted the same way.
    """
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    ok = np.isfinite(time) & np.isfinite(flux)
    if quality is not None:
        ok &= np.asarray(quality) == 0
    order = np.argsort(time[ok])
    time, flux = time[ok][order], flux[ok][order]
    extra = tuple(np.asarray(e, float)[ok][order] for e in extra)
    return time, flux / np.nanmedian(flux), extra


def running_median(time, flux, window=1.0):
    """Median of points within +/- window/2 days of each point."""
    lo = np.searchsorted(time, time - window / 2)
    hi = np.searchsorted(time, time + window / 2)
    trend = np.empty_like(flux)
    for i in range(len(flux)):
        trend[i] = np.median(flux[lo[i]:hi[i]])
    return trend


def local_quadratic_trend(time, flux, window=0.75, step=0.03, n_iter=3, clip=3.0, exclude=None):
    """Robust trend: sliding quadratic fit with iterative clipping.

    Follows stellar variability of ~1-2 day periods that a plain median
    leaves behind. A 0.75-day window keeps transits up to ~6 h.
    """
    grid = np.arange(time.min(), time.max() + step, step)
    vals = np.full(grid.size, np.nan)
    for j, g in enumerate(grid):
        lo, hi = np.searchsorted(time, [g - window / 2, g + window / 2])
        if hi - lo < 20:
            continue
        x, y = time[lo:hi] - g, flux[lo:hi]
        base = np.ones(x.size, bool) if exclude is None else ~exclude[lo:hi]
        if base.sum() < 10:
            continue
        m = base.copy()
        for _ in range(n_iter):
            c = np.polyfit(x[m], y[m], 2)
            r = y - np.polyval(c, x)
            s = 1.4826 * np.median(np.abs(r[m]))
            m = base & (np.abs(r) < clip * s) if s > 0 else m
            if m.sum() < 10:
                break
        vals[j] = c[-1]
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        return running_median(time, flux)
    return np.interp(time, grid[ok], vals[ok])


def flatten(time, flux, window=0.75, clip_sigma=4.0):
    trend = local_quadratic_trend(time, flux, window)
    flat = flux / trend
    resid = flat - 1.0
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    keep = resid < clip_sigma * mad  # clip only upward outliers (flares)
    return keep, flat, mad


def box_power(bls, noise, periods, durations, oversample):
    settings = dict(objective="likelihood", oversample=oversample)
    if not gpu_bls.enabled():
        return bls.power(periods, durations, **settings)
    result = gpu_bls.power(bls.t, bls.y, noise, periods, durations, oversample)
    # with gaps in the data several periods can fit equally well: exact values decide between them
    close = np.flatnonzero(result.power >= result.power.max() * (1 - TIE))
    exact = bls.power(periods[close], durations, **settings)
    for name in ("power", "transit_time", "duration"):
        getattr(result, name)[close] = getattr(exact, name)
    return result


def bls_search(time, flat, noise, min_period=0.5, max_period=None, n_periods=20000,
               durations=DURATIONS_D):
    baseline = time.max() - time.min()
    if max_period is None:
        max_period = baseline / 2.0
    max_period = min(max_period, baseline / 2.0)
    if max_period <= min_period:
        return None
    dy = np.full_like(flat, noise)
    bls = BoxLeastSquares(time, flat, dy)
    # transits may drift by at most a third of their length over the whole span
    n_needed = int(3 * baseline / LONG_SPAN_DURATION * np.log(max_period / min_period))
    long_span = n_needed > n_periods
    if long_span:
        periods = np.geomspace(min_period, max_period, n_needed)
    else:
        periods = np.sort(1 / np.linspace(1 / max_period, 1 / min_period, n_periods))
    durs = durations[durations < min_period]
    res = box_power(bls, noise, periods, durs, LONG_SPAN_OVERSAMPLE if long_span else 10)
    power = np.asarray(res.power)
    i = int(np.nanargmax(power))
    sde = (power[i] - np.nanmean(power)) / np.nanstd(power)
    P, t0, dur = float(res.period[i]), float(res.transit_time[i]), float(res.duration[i])
    stats = bls.compute_stats(P, dur, t0)
    depth, derr = (float(x) for x in stats["depth"])
    return Signal(P, t0, dur, depth, derr, depth / derr if derr > 0 else 0.0, float(sde),
                  stats), (np.asarray(res.period), power)


def transit_mask(time, period, t0, duration, pad=1.5):
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    return np.abs(phase) < pad * duration / 2


def search(time, flat, noise, max_signals=2, **kw):
    """Iterative BLS: find a signal, mask it, search again."""
    out = []
    t, f = time.copy(), flat.copy()
    for _ in range(max_signals):
        r = bls_search(t, f, noise, **kw)
        if r is None:
            break
        sig, pgram = r
        out.append((sig, pgram))
        m = transit_mask(t, sig.period, sig.t0, sig.duration)
        t, f = t[~m], f[~m]
        if len(t) < 200:
            break
    return out


def refit(time, flux, sig, noise, window=0.75):
    """Re-detrend with the transits masked, then re-measure depth and stats.

    The first flatten pulls part of each transit into the trend, so depths
    come out low. CTOI numbers should come from this refit.
    """
    m = transit_mask(time, sig.period, sig.t0, sig.duration, pad=2.0)
    flat = flux / local_quadratic_trend(time, flux, window, exclude=m)
    bls = BoxLeastSquares(time, flat, np.full_like(flat, noise))
    # fine search around the detection: period +/-0.4% (less over long spans), durations every ~15 min
    width = min(0.004, 3 * sig.duration / np.ptp(time))
    periods = np.linspace(sig.period * (1 - width), sig.period * (1 + width), 400)
    d0 = sig.duration
    durs = np.arange(max(0.02, 0.6 * d0), min(1.6 * d0, 0.12 * periods.min(), 0.3) + 1e-9, 0.005)
    if durs.size == 0:
        durs = np.array([min(d0, 0.12 * periods.min())])
    fine = box_power(bls, noise, periods, durs, 20)
    i = int(np.nanargmax(fine.power))
    sig = Signal(float(fine.period[i]), float(fine.transit_time[i]), float(fine.duration[i]),
                 0, 0, 0, sig.sde)
    stats = bls.compute_stats(sig.period, sig.duration, sig.t0)
    depth, derr = (float(x) for x in stats["depth"])
    return Signal(sig.period, sig.t0, sig.duration, depth, derr,
                  depth / derr if derr > 0 else 0.0, sig.sde, stats), flat
