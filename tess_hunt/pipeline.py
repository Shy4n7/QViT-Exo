"""Process one light curve: clean -> flatten -> BLS -> vet -> score."""
from __future__ import annotations

import numpy as np

from .detect import clean, flatten, refit, search, transit_mask
from .score import baseline_score
from .vet import vet


def process(star, time, flux, quality=None, centroid=None, known_nearby=(), qvit=None,
            max_signals=2, max_period=None):
    extra = centroid if centroid is not None else ()
    t, f, ex = clean(time, flux, quality, extra)
    if len(t) < 500:
        return []
    keep, flat, noise = flatten(t, f)
    t, f, flat = t[keep], f[keep], flat[keep]
    cen = tuple(e[keep] for e in ex) if centroid is not None else None
    rows = []
    prior = np.zeros(t.size, bool)  # transits of signals already found
    for sig0, pgram in search(t, flat, noise, max_signals=max_signals, max_period=max_period):
        tt, ff = t[~prior], f[~prior]
        cc = tuple(c[~prior] for c in cen) if cen is not None else None
        sig, flat_m = refit(tt, ff, sig0, noise)
        prior |= transit_mask(t, sig.period, sig.t0, sig.duration)
        ok, checks = vet(sig, tt, flat_m, cc, star, known_nearby)
        row = dict(tic=star.get("tic"), pool=star.get("pool"), sector=star.get("sector"),
                   tmag=star.get("tmag"), period=sig.period, t0=sig.t0,
                   depth_ppm=sig.depth * 1e6, dur_h=sig.duration * 24, snr=sig.snr,
                   sde=sig.sde, odd_even_difference=abs(sig.stats["depth_odd"][0] - sig.stats["depth_even"][0]) / abs(sig.depth), passed=ok, score=baseline_score(sig, checks),
                   failed=";".join(k for k, v in checks.items() if not v[0]),
                   **{f"chk_{k}": v[1] for k, v in checks.items()})
        if qvit is not None:
            try:
                row["qvit_prob"] = qvit(t, flat, sig.period, sig.t0, sig.duration, star)
            except Exception as e:  # keep the search going if the model fails
                row["qvit_prob"] = np.nan
                row["qvit_error"] = str(e)[:120]
        rows.append((row, sig, (tt, ff, flat_m, pgram, checks)))
    return rows
