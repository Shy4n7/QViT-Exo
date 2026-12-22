"""Turn a multi-quarter light curve and a candidate ephemeris into model inputs.

Three inputs per candidate, all measured from the light curve itself:
    views     (2, 2001)      row 0 whole orbit, row 1 zoom on the transit (first 201 values)
    image     (4, 64, 64)    distance plot + GADF of the zoom, then of the whole orbit
    features  (N_FEATURES,)  vetting diagnostics listed in FEATURE_NAMES

Only period, epoch and duration come from the catalog.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from src.data.imaging import generate_image_pair

GLOBAL_BINS = 2001
LOCAL_BINS = 201
IMAGE_SIZE = 64
LOCAL_HALF_WIDTH = 4.0   # in transit durations
LOCAL_BIN_WIDTH = 0.16   # in transit durations, wider than the bin spacing on purpose
TREND_WINDOW_DAYS = 1.5
GAP_DAYS = 0.5
CLIP_SIGMA = 5.0
MIN_POINTS = 100
SIGMA_CAP = 100.0
SUN_TEFF = 5800.0
EARTH_RADII_PER_SUN = 109.1

FEATURE_NAMES = (
    "log_period", "log_duration", "duty_cycle", "log_depth", "log_snr", "log_n_transits",
    "odd_even_sigma", "secondary_sigma", "secondary_depth_ratio", "half_phase_sigma",
    "centroid_sigma", "centroid_shift", "transit_scatter", "flat_bottom", "asymmetry",
    "star_teff", "log_star_radius", "log_planet_radius",
)
N_FEATURES = len(FEATURE_NAMES)


def zoom_duration_fraction(period: float, duration: float) -> float:
    """Transit duration as a fraction of the zoomed time axis."""
    return max(1 / (2 * LOCAL_HALF_WIDTH), duration / period)


@dataclass(frozen=True)
class CandidateViews:
    views: np.ndarray
    image: np.ndarray
    features: np.ndarray


def robust_std(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else 0.0


def days_from_transit(time: np.ndarray, period: float, epoch: float) -> np.ndarray:
    return (time - epoch + 0.5 * period) % period - 0.5 * period


def _segments(time: np.ndarray, quarter_lengths: np.ndarray | None) -> list[slice]:
    breaks = set((np.flatnonzero(np.diff(time) > GAP_DAYS) + 1).tolist())
    if quarter_lengths is not None:
        breaks |= set(np.cumsum(quarter_lengths)[:-1].tolist())
    edges = [0, *sorted(breaks), len(time)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _trend(time: np.ndarray, y: np.ndarray, in_transit: np.ndarray, window_days: float) -> np.ndarray:
    """Smooth trend that never sees the transit: it is bridged by a straight line first."""
    good = ~in_transit
    if good.sum() < 10:
        return np.full_like(y, np.median(y))
    bridged = np.interp(time, time[good], y[good])
    cadence = np.median(np.diff(time))
    window = min(int(window_days / cadence), len(y)) // 2 * 2 - 1
    if window < 5:
        return np.full_like(y, np.median(y[good]))
    first = savgol_filter(bridged, window, 2)
    resid = bridged - first
    ok = np.abs(resid) <= CLIP_SIGMA * max(robust_std(resid), 1e-12)
    return savgol_filter(np.interp(time, time[ok], bridged[ok]), window, 2) if ok.sum() > 10 else first


def flatten(time, y, period, epoch, duration, quarter_lengths=None, additive=False) -> np.ndarray:
    """Remove slow variation per segment. Returns values centred on 0."""
    in_transit = np.abs(days_from_transit(time, period, epoch)) < 0.75 * duration
    window = max(TREND_WINDOW_DAYS, 4 * duration)
    if in_transit.mean() > 0.5:
        in_transit = np.zeros_like(in_transit)
    out = np.empty_like(y, dtype=np.float64)
    for s in _segments(time, quarter_lengths):
        trend = _trend(time[s], y[s].astype(np.float64), in_transit[s], window)
        out[s] = y[s] - trend if additive else y[s] / np.where(trend == 0, 1.0, trend) - 1.0
    return out


def binned_median(x: np.ndarray, y: np.ndarray, centres: np.ndarray, width: float) -> np.ndarray:
    order = np.argsort(x)
    x, y = x[order], y[order]
    lo = np.searchsorted(x, centres - width / 2)
    hi = np.searchsorted(x, centres + width / 2)
    vals = np.array([np.median(y[a:b]) if b > a else np.nan for a, b in zip(lo, hi)])
    ok = np.isfinite(vals)
    return np.interp(centres, centres[ok], vals[ok]) if ok.any() else np.zeros_like(centres)


def _mean_and_error(y: np.ndarray, noise: float) -> tuple[float, float]:
    return (float(np.mean(y)), noise / np.sqrt(len(y))) if len(y) else (0.0, np.inf)


def _difference_sigma(a: np.ndarray, b: np.ndarray, noise: float) -> float:
    (ma, ea), (mb, eb) = _mean_and_error(a, noise), _mean_and_error(b, noise)
    err = np.hypot(ea, eb)
    return min(abs(ma - mb) / err, SIGMA_CAP) if np.isfinite(err) and err > 0 else 0.0


def _secondary(dt, flat, period, duration, noise) -> tuple[float, float, float]:
    """Strongest dip away from the transit: (sigma, depth, sigma at half phase)."""
    offsets = np.arange(1.5 * duration, period - 1.5 * duration, 0.5 * duration)
    if not len(offsets):
        return 0.0, 0.0, 0.0
    phase = dt % period
    order = np.argsort(phase)
    phase, y = phase[order], flat[order]
    total = np.concatenate([[0.0], np.cumsum(y)])

    def dip(centre):
        lo, hi = np.searchsorted(phase, [centre - duration / 2, centre + duration / 2])
        n = np.maximum(hi - lo, 0)
        depth = -(total[hi] - total[lo]) / n if n >= 3 else 0.0
        return depth * np.sqrt(n) / noise, depth

    sigmas, depths = np.array([dip(c) for c in offsets]).T
    best = int(np.argmax(sigmas))
    return float(sigmas[best]), float(depths[best]), float(dip(0.5 * period)[0])


def _centroid(time, dt, cx, cy, period, epoch, duration, quarter_lengths) -> tuple[float, float]:
    """Largest-axis shift of the light centre in transit: (sigma, pixels)."""
    sigmas, shifts = [], []
    for c in (cx, cy):
        if c is None:
            continue
        ok = np.isfinite(c)
        if ok.sum() < MIN_POINTS:
            continue
        filled = np.interp(time, time[ok], c[ok])
        flat = flatten(time, filled, period, epoch, duration, quarter_lengths, additive=True)
        inside, outside = flat[np.abs(dt) < duration / 2], flat[np.abs(dt) > duration]
        noise = robust_std(outside)
        if len(inside) and noise > 0:
            shifts.append(abs(float(np.mean(inside))))
            sigmas.append(shifts[-1] * np.sqrt(len(inside)) / noise)
    return (max(sigmas), max(shifts)) if sigmas else (0.0, 0.0)


def _features(time, dt, flat, cx, cy, period, epoch, duration, quarter_lengths) -> np.ndarray:
    half = duration / 2
    inside = np.abs(dt) < half
    noise = max(robust_std(flat[np.abs(dt) > duration]), 1e-9)
    number = np.round((time - epoch) / period).astype(int)
    depth = -float(np.mean(flat[inside])) if inside.any() else 0.0
    snr = depth * np.sqrt(inside.sum()) / noise

    counts = np.unique(number[inside], return_counts=True)
    events = [n for n, c in zip(*counts) if c >= 2]
    event_depths = np.array([-np.mean(flat[inside & (number == n)]) for n in events[:200]])
    event_errors = np.array([noise / np.sqrt((inside & (number == n)).sum()) for n in events[:200]])
    scatter = float(np.sqrt(np.mean(((event_depths - depth) / event_errors) ** 2))) if events else 0.0

    core, edge = flat[np.abs(dt) < half / 2], flat[inside & (np.abs(dt) >= half / 2)]
    core_depth = -np.mean(core) if len(core) else 0.0
    edge_depth = -np.mean(edge) if len(edge) else 0.0
    sec_sigma, sec_depth, half_phase = _secondary(dt, flat, period, duration, noise)
    cen_sigma, cen_shift = _centroid(time, dt, cx, cy, period, epoch, duration, quarter_lengths)

    values = {
        "log_period": np.log10(period),
        "log_duration": np.log10(duration * 24),
        "duty_cycle": duration / period,
        "log_depth": np.log10(max(depth, 1e-6)),
        "log_snr": np.log10(max(snr, 0.1)),
        "log_n_transits": np.log10(max(len(events), 0.5)),
        "odd_even_sigma": _difference_sigma(flat[inside & (number % 2 == 1)], flat[inside & (number % 2 == 0)], noise),
        "secondary_sigma": sec_sigma,
        "secondary_depth_ratio": np.clip(sec_depth / max(depth, 1e-6), -2, 2),
        "half_phase_sigma": half_phase,
        "centroid_sigma": cen_sigma,
        "centroid_shift": np.log10(max(cen_shift, 1e-6)),
        "transit_scatter": min(scatter, SIGMA_CAP),
        "flat_bottom": np.clip(edge_depth / core_depth, -1, 2) if core_depth > 0 else 0.0,
        "asymmetry": _difference_sigma(flat[inside & (dt < 0)], flat[inside & (dt >= 0)], noise),
    }
    compress = {"odd_even_sigma", "secondary_sigma", "half_phase_sigma", "centroid_sigma", "transit_scatter", "asymmetry"}
    return np.array([np.arcsinh(v) if k in compress else v for k, v in values.items()], np.float32)


def _star_features(log_depth, star_radius, star_teff) -> list[float]:
    """Temperature (1000 K), log radius (Sun) and log planet radius (Earth).

    Unknown stars count as Sun-like. Values are rounded so that neither the
    fill value nor a catalogue's precision can identify a star.
    """
    known = [v is not None and np.isfinite(v) and v > 0 for v in (star_radius, star_teff)]
    log_radius = round(np.log10(star_radius) / 0.05) * 0.05 if known[0] else 0.0
    teff = round((star_teff if known[1] else SUN_TEFF) / 200) * 0.2
    return [teff, log_radius, log_depth / 2 + log_radius + np.log10(EARTH_RADII_PER_SUN)]


def make_views(time, flux, period, epoch, duration, cx=None, cy=None, quarter_lengths=None,
               star_radius=None, star_teff=None) -> CandidateViews:
    """period, epoch and duration in days, on the same clock as time; star in solar radii and kelvin."""
    time, flux = np.asarray(time, np.float64), np.asarray(flux, np.float64)
    if len(time) < MIN_POINTS:
        raise ValueError(f"only {len(time)} usable cadences")
    if not (period > 0 and duration > 0 and np.isfinite(epoch)):
        raise ValueError("period, epoch and duration must be positive and finite")
    duration = min(duration, 0.5 * period)

    flat = flatten(time, flux, period, epoch, duration, quarter_lengths)
    dt = days_from_transit(time, period, epoch)
    keep = flat < CLIP_SIGMA * max(robust_std(flat), 1e-9)  # flares only: dips are the signal
    if not (np.abs(dt[keep]) < duration / 2).any():
        raise ValueError("no cadence falls inside a transit")

    half_width = min(LOCAL_HALF_WIDTH * duration, 0.5 * period)
    global_x = np.linspace(-0.5 * period, 0.5 * period, GLOBAL_BINS)
    local_x = np.linspace(-half_width, half_width, LOCAL_BINS)
    whole = binned_median(dt[keep], flat[keep], global_x, max(period / GLOBAL_BINS, LOCAL_BIN_WIDTH * duration))
    zoom = binned_median(dt[keep], flat[keep], local_x, max(LOCAL_BIN_WIDTH * duration, 2 * half_width / LOCAL_BINS))

    core = np.abs(local_x) < duration / 4
    scale = max(-float(np.median(zoom[core])), 2 * robust_std(zoom[np.abs(local_x) > duration]), 1e-6)
    whole, zoom = (np.clip(v / scale, -3, 2).astype(np.float32) for v in (whole, zoom))

    views = np.zeros((2, GLOBAL_BINS), np.float32)
    views[0], views[1, :LOCAL_BINS] = whole, zoom
    image = np.concatenate([generate_image_pair(zoom, IMAGE_SIZE), generate_image_pair(whole, IMAGE_SIZE)])
    features = _features(time[keep], dt[keep], flat[keep], None if cx is None else np.asarray(cx)[keep],
                         None if cy is None else np.asarray(cy)[keep], period, epoch, duration, None)
    star = _star_features(float(features[FEATURE_NAMES.index("log_depth")]), star_radius, star_teff)
    features = np.concatenate([features, np.float32(star)])
    return CandidateViews(views, image, np.nan_to_num(features))
