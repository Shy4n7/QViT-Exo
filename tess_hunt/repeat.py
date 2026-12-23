"""Do the dips come back on schedule in sectors that the search did not use?

A planet must dip again, while noise and single glitches do not. Sectors that
the source of the search does not have are taken from QLP.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .detect import flatten
from .mast_fast import download, products, read_lc
from .sectors import join_sectors
from .targets import POOLS

log = logging.getLogger(__name__)

MAX_NEW_SECTORS = 12
SHIFTS = np.linspace(-0.5, 0.5, 5)  # in durations
ENOUGH_SIGNAL = 7.0  # signal strength the known depth must reach in the new sectors
# scripts/check_repeats_tess.py: none of 121 planet signals falls below this depth
MIN_DEPTH_KEPT = 0.5
REAL_SIGNAL = 4.0  # a dip this clear is real, even if it is shallower


def with_qlp(rows, tics) -> list[tuple[int, int, str]]:
    """rows plus the sectors that only QLP has."""
    have = {(tic, sector) for tic, sector, _ in rows}
    return [*rows, *(row for row in products(dict.fromkeys(tics), "QLP") if row[:2] not in have)]


def read(path, author: str):
    """time, flux and quality."""
    return read_lc(path, "QLP" if "hlsp_qlp" in str(path) else author)[:3]


def unused_sectors(rows, tic: int, used: set[int]) -> dict[int, str]:
    """sector -> file of the nearest sectors that were not searched."""
    found = {sector: url for t, sector, url in rows if t == tic and sector <= 200 and sector not in used}
    return {s: found[s] for s in sorted(found, key=lambda s: min(abs(s - u) for u in used))[:MAX_NEW_SECTORS]}


def _flat(parts):
    time, flux, _, _ = join_sectors([(t, f, q, (np.zeros(t.size), np.zeros(t.size))) for t, f, q, *_ in parts])
    keep, flat, _ = flatten(time, flux)
    return time[keep], 1 - flat[keep]


def _dip(time, dip, period, epoch, duration):
    """Mean depth and number of points in the transits, without the deepest transit."""
    event = np.round((time - epoch) / period)
    inside = np.abs(time - epoch - event * period) < duration / 2
    names, index = np.unique(event[inside], return_inverse=True)
    if len(names) < 2:
        return np.nan, 0
    total, count = np.bincount(index, dip[inside]), np.bincount(index)
    rest = np.arange(len(names)) != np.argmax(total / count)
    return total[rest].sum() / count[rest].sum(), int(count[rest].sum())


def repeat_check(used, new, period: float, epoch: float, duration: float) -> dict:
    """used, new: (time, flux, quality, centroid) per sector. depth_kept is the new depth as a fraction of the old one."""
    time, dip = _flat(used)
    old, _ = _dip(time, dip, period, epoch, duration)
    span = np.ptp(time)
    middle = epoch + np.round((time.mean() - epoch) / period) * period
    time, dip = _flat(new)
    noise = 1.4826 * np.median(np.abs(dip - np.median(dip)))
    slack = duration * period / span  # the period may be off by this much
    drift = np.abs(time - middle).max() / period * slack
    periods = np.linspace(period - slack, period + slack, int(4 * drift / duration) | 1)
    tries = [_dip(time, dip, p, middle + shift * duration, duration) for p in periods for shift in SHIFTS]
    depth, points = max(tries, key=lambda t: t[0] * np.sqrt(t[1]) if t[1] else -np.inf)
    return {"depth_kept": depth / old, "expected_signal": old * np.sqrt(points) / noise, "new_signal": depth * np.sqrt(points) / noise}


def repeats(result: dict) -> bool | None:
    """None if the new sectors cannot tell."""
    if not result["expected_signal"] >= ENOUGH_SIGNAL:
        return None
    return bool(result["depth_kept"] >= MIN_DEPTH_KEPT or result["new_signal"] >= REAL_SIGNAL)


def check_star(candidate: dict, rows, author: str, cache) -> dict:
    """rows: the light curves at MAST (tic, sector, url)."""
    tic, searched = candidate["tic"], candidate.get("sectors")
    used = {int(s) for s in searched.split(";")} if isinstance(searched, str) else {int(candidate["sector"])}
    files = [{s: u for t, s, u in rows if t == tic and s in used}, unused_sectors(rows, tic, used)]
    if not all(files):
        return {"repeats": None}
    parts = [[read(path, author) for _, path in download([{"tic": tic, "url": u} for u in urls.values()], cache)] for urls in files]
    result = repeat_check(*parts, candidate["period"], candidate["t0"], candidate["dur_h"] / 24)
    return {**result, "repeats": repeats(result)}


def add_repeat_check(candidates: pd.DataFrame, cache) -> pd.DataFrame:
    """Adds repeats: True, False or None if there is no way to tell."""
    answers = pd.Series(index=candidates.index, dtype=object)
    for pool, group in candidates.groupby("pool"):
        author = POOLS[pool]["author"]
        rows = with_qlp(products(dict.fromkeys(group["tic"]), author), group["tic"])
        for i, candidate in group.iterrows():
            try:
                answers[i] = check_star(candidate.to_dict(), rows, author, cache)
            except Exception as e:
                log.warning("repeat check failed TIC %s: %s", candidate["tic"], e)
                answers[i] = {"repeats": None}
    added = {name: pd.Series([a.get(name) for a in answers], index=candidates.index, dtype=object)
             for name in ("repeats", "depth_kept", "expected_signal", "new_signal")}
    return candidates.assign(**added)
