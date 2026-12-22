"""Saves what scripts/run_triceratops.py needs to know about a candidate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from .detect import transit_mask

BINS = 100
WINDOW = 2.5  # transit durations on each side of the middle
OPTIMAL_APERTURE = 2  # bit in the aperture image of SPOC files


def aperture_pixels(path) -> list[list[int]] | None:
    """[column, row] of the pixels the light curve was made from; None if the file does not say."""
    with fits.open(path) as hdus:
        if "APERTURE" not in hdus:
            return None
        image, header = hdus["APERTURE"].data, hdus["APERTURE"].header
    rows, columns = np.nonzero(image & OPTIMAL_APERTURE)
    return [[int(c + header["CRVAL1P"]), int(r + header["CRVAL2P"])] for r, c in zip(rows, columns)] or None


def fold_and_bin(time, flat, period, t0, duration) -> dict:
    """Days from mid-transit, mean flux and its error, for the phases around the transit."""
    phase = (time - t0 + period / 2) % period - period / 2
    width = min(WINDOW * duration, period / 2)
    near = np.abs(phase) < width
    bins = np.minimum(((phase[near] + width) / (2 * width) * BINS).astype(int), BINS - 1)
    counts = np.bincount(bins, minlength=BINS)
    used = counts > 0
    out = flat[~transit_mask(time, period, t0, duration)]
    scatter = 1.4826 * np.median(np.abs(out - np.median(out)))
    return {"time": (np.bincount(bins, phase[near], BINS)[used] / counts[used]).tolist(),
            "flux": (np.bincount(bins, flat[near], BINS)[used] / counts[used]).tolist(),
            "error": float(scatter / np.sqrt(np.median(counts[used])))}


def save_folded(folder: Path, star: dict, path: str, sig, time, flat) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    content = {"tic": int(star["tic"]), "sector": int(star["sector"]), "aperture": aperture_pixels(path), "period": sig.period, "depth": sig.depth,
               "exposure": float(np.median(np.diff(time))), **fold_and_bin(time, flat, sig.period, sig.t0, sig.duration)}
    (folder / file_name(star["tic"], sig.period)).write_text(json.dumps(content))


def file_name(tic: int, period: float) -> str:
    return f"TIC{tic}_P{period:.3f}.json"
