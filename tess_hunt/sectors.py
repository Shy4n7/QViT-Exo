"""Search one star in one or several TESS sectors at once."""
from __future__ import annotations

import logging

import numpy as np

from .detect import transit_mask
from .mast_fast import read_lc
from .pipeline import process

log = logging.getLogger(__name__)

KEPLER_CADENCE = 0.0204  # days, also about the slowest TESS full-frame cadence
MIN_POINTS = 100
ENOUGH_TRANSITS = 3
MAX_PERIOD = 55.0  # days, about half of four sectors; longer orbits make a search of many sectors very slow


def bin_like_kepler(time, *columns):
    _, inverse = np.unique(np.floor(time / KEPLER_CADENCE).astype(int), return_inverse=True)
    count = np.bincount(inverse)
    return [np.bincount(inverse, c) / count for c in (time, *columns)]


def join_sectors(parts):
    """parts: (time, flux, quality, centroid) per sector -> (time, flux, centroid, observed days).

    Flux is scaled to 1 and centroids to 0 in every sector, because each sector
    puts the star on a different camera pixel.
    """
    joined = []
    for time, flux, quality, centroid in parts:
        ok = np.isfinite(time) & np.isfinite(flux) & (np.asarray(quality) == 0) & np.isfinite(centroid).all(axis=0)
        if ok.sum() < MIN_POINTS:
            continue
        cx, cy = (c[ok] - np.median(c[ok]) for c in centroid)
        joined.append(bin_like_kepler(time[ok], flux[ok] / np.median(flux[ok]), cx, cy))
    if not joined:
        raise ValueError("no usable sector")
    joined.sort(key=lambda part: part[0][0])
    time, flux, cx, cy = (np.concatenate(c) for c in zip(*joined))
    return time, flux, (cx, cy), sum(float(np.ptp(part[0])) for part in joined)


def sector_for_pixels(times: dict[int, np.ndarray], sig) -> int:
    """The earliest sector with enough transits for the pixel check: later files are up to nine times larger."""
    def transits(sector):
        time = times[sector]
        inside = time[transit_mask(time, sig.period, sig.t0, sig.duration, pad=1.0)]
        return len(np.unique(np.round((inside - sig.t0) / sig.period)))
    counts = {sector: transits(sector) for sector in sorted(times)}
    enough = min(ENOUGH_TRANSITS, max(counts.values()))
    return next(sector for sector, n in counts.items() if n >= enough)


def join_light_curves(paths):
    """(time, flux, centroid x, centroid y, points per sector) of one star for the models, or None."""
    parts = []
    for path in paths:
        try:
            time, flux, quality, centroid, _ = read_lc(path, "TESS-SPOC")
        except (KeyError, OSError):
            continue
        ok = np.isfinite(time) & np.isfinite(flux) & (quality == 0) & np.isfinite(centroid[0]) & np.isfinite(centroid[1])
        if ok.sum() > 100:
            parts.append(bin_like_kepler(time[ok], flux[ok] / np.median(flux[ok]), centroid[0][ok], centroid[1][ok]))
    if not parts:
        return None
    parts.sort(key=lambda p: p[0][0])
    time, flux, cx, cy = (np.concatenate(c) for c in zip(*parts))
    return time, flux, cx, cy, np.array([len(p[0]) for p in parts])


def search_star(star, files: dict[int, str], author="TESS-SPOC", known_nearby=(), qvit=None):
    """files: sector -> light curve path. Returns (star, observed windows, results of process)."""
    parts, cameras, header = {}, {}, {}
    for sector, path in sorted(files.items()):
        try:
            *parts[sector], header = read_lc(path, author)
            cameras[sector] = {"camera": header["camera"], "ccd": header["ccd"]}
        except (KeyError, OSError) as e:
            log.warning("read failed %s: %s", path, e)
            parts.pop(sector, None)
    if not parts:
        raise ValueError("no readable light curve")
    star = {**star, "radius": star.get("radius") or header["radius"], "teff": star.get("teff") or header["teff"]}
    if len(parts) == 1:
        (time, flux, quality, centroid), = parts.values()
        found = process(star, time, flux, quality, centroid, known_nearby, qvit)
    else:
        time, flux, centroid, observed = join_sectors(parts.values())
        found = process(star, time, flux, None, centroid, known_nearby, qvit, max_period=min(observed / 2, MAX_PERIOD))
    times = {s: p[0][np.isfinite(p[0]) & np.isfinite(p[1])] for s, p in parts.items()}
    times = {s: t for s, t in times.items() if len(t)}
    windows = [(float(t.min()), float(t.max())) for t in times.values()]
    searched = ";".join(map(str, times))
    out = []
    for row, sig, rest in found:
        sector = sector_for_pixels(times, sig)
        out.append(({**row, "sector": sector, **cameras[sector], "sectors": searched}, sig, rest))
    return star, windows, out
