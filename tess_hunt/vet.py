"""False-positive vetting for a BLS signal.

Each check returns (passed: bool, value, note). A signal is a candidate only
if every HARD check passes. SOFT checks lower the score and are shown in the
report for a human to judge.
"""
from __future__ import annotations

import numpy as np

from .detect import Signal, transit_mask

RSUN_PER_RJUP = 9.73
# Both limits were set on labelled TESS stars outside the blind test. The errors
# assume white noise, so 3 sigma alone rejected a third of the real planets.
MAX_CENTROID_SIGMA = 8.0
MIN_ODD_EVEN_DIFFERENCE = 0.15  # fraction of the depth
# A transit this short would have to graze the edge of the star. No known planet of
# the stars outside the blind test falls below it.
MIN_DURATION_RATIO = 0.25  # of a transit across the middle of the star

WAVES = (2, 3, 4, 5, 6)  # the search starts at 0.5 days and finds a faster wave at a multiple of its period


def _sig(a, b):
    """Significance of the difference of two (value, err) pairs."""
    (va, ea), (vb, eb) = a, b
    s = np.hypot(ea, eb)
    return abs(va - vb) / s if s > 0 else 0.0


def short_wave(time, flat, sig: Signal) -> float:
    """How much better a wave at a fraction of the period explains the light than the dips do. Above 1 the wave is better.

    The dips of a planet stay below 1 at every fraction, because they are short.
    """
    light = flat - flat.mean()
    inside = transit_mask(time, sig.period, sig.t0, sig.duration, pad=1.0)
    if not 0 < inside.sum() < inside.size:
        return 0.0
    dips = inside.sum() * light[inside].mean() ** 2 + (~inside).sum() * light[~inside].mean() ** 2
    best = 0.0
    for n in WAVES:
        angle = 2 * np.pi * n * (time - sig.t0) / sig.period
        waves = np.column_stack([np.ones(time.size), np.cos(angle), np.sin(angle)])
        best = max(best, np.sum((waves @ np.linalg.lstsq(waves, light, rcond=None)[0]) ** 2))
    return float(best / dips) if dips > 0 else 0.0


def expected_duration_days(period, r_star=1.0, m_star=1.0):
    """Central-transit duration for a circular orbit (days)."""
    a_rsun = 215.03 * (m_star * (period / 365.25) ** 2) ** (1 / 3)
    return period / np.pi * np.arcsin(min(1.0, r_star / a_rsun))


def vet(sig: Signal, time, flat, centroid=None, star=None, known_nearby=()):
    """Run all checks. centroid = (cx, cy) arrays aligned with time, or None.
    star = dict(radius=..., mass=..., tmag=...) from the FITS header, or {}.
    known_nearby = list of (name, period) for catalogued objects within 2'.
    """
    st = sig.stats
    star = star or {}
    checks = {}

    # 1. detection strength (SPOC uses 7.1 sigma)
    checks["snr>=7.1"] = (sig.snr >= 7.1, round(sig.snr, 1), "hard")
    checks["sde>=8"] = (sig.sde >= 8.0, round(sig.sde, 1), "hard")

    # 2. at least 2 transits with data
    n_tr = int(np.sum(np.asarray(st["per_transit_count"]) > 0))
    checks["n_transits>=2"] = (n_tr >= 2, n_tr, "hard")

    # 3. no single event carries the detection (systematics, one-off dips)
    ll = np.asarray(st["per_transit_log_likelihood"], float)
    ll = ll[np.asarray(st["per_transit_count"]) > 0]
    frac = float(ll.max() / ll.sum()) if ll.size and ll.sum() > 0 else 1.0
    lim = max(0.6, 1.5 / max(n_tr, 1))
    checks["no_dominant_event"] = (frac < lim, round(frac, 2), "hard")

    # 4. odd/even depth (EB at twice the period)
    oe = _sig(st["depth_odd"], st["depth_even"])
    different = abs(st["depth_odd"][0] - st["depth_even"][0]) > MIN_ODD_EVEN_DIFFERENCE * abs(sig.depth)
    checks["odd_even_equal"] = (not (oe >= 3.0 and different), round(oe, 2), "hard")

    # 5. secondary eclipse at phase 0.5
    dp, dpe = st["depth_phased"]
    sec = dp / dpe if dpe > 0 else 0.0
    checks["secondary<3sig"] = (sec < 3.0, round(sec, 2), "hard")

    # 6. depth sanity (deeper than 5% is almost always a stellar eclipse)
    checks["depth<5%"] = (sig.depth < 0.05, round(sig.depth * 1e6), "hard")

    # 7. planet radius from depth and stellar radius
    rs = star.get("radius") or np.nan
    rp_rj = np.sqrt(max(sig.depth, 0)) * rs * RSUN_PER_RJUP if np.isfinite(rs) else np.nan
    checks["rp<2RJ"] = (not (rp_rj > 2.0), None if np.isnan(rp_rj) else round(rp_rj, 2), "hard")
    # planets can measure a little above 2, but nothing above 3 is one. This limit also holds when a model judges the rest
    checks["rp<3RJ"] = (not (rp_rj > 3.0), checks["rp<2RJ"][1], "hard")

    # 8. duration consistent with the star (too long -> giant host or EB)
    ms = star.get("mass") or (rs if np.isfinite(rs) else 1.0)
    exp_d = expected_duration_days(sig.period, rs if np.isfinite(rs) else 1.0, ms)
    ratio = sig.duration / exp_d if exp_d > 0 else np.nan
    # orbit must clear the star comfortably (a/R* > 2), else it is not a planet
    a_rsun = 215.03 * ((ms or 1.0) * (sig.period / 365.25) ** 2) ** (1 / 3)
    a_rs = a_rsun / (rs if np.isfinite(rs) else 1.0)
    checks["orbit_outside_star"] = (a_rs > 2.0, round(float(a_rs), 2), "hard")

    duty = sig.duration / sig.period
    checks["duty_cycle<0.15"] = (duty < 0.15, round(duty, 3), "hard")
    checks["duration_ok"] = (ratio < 2.5, round(float(ratio), 2), "soft")
    checks["not_too_short"] = (not (np.isfinite(rs) and ratio < MIN_DURATION_RATIO), round(float(ratio), 2), "hard")

    # 9. sinusoid-like variability instead of a box (spots, pulsators).
    # astropy: harmonic_delta_log_likelihood > 0 means a sinusoid fits better.
    h = float(st["harmonic_delta_log_likelihood"])
    checks["not_sinusoid"] = (h < 0, round(h, 1), "hard")

    # a faster wave, found at a multiple of its period
    wave = short_wave(np.asarray(time), np.asarray(flat), sig)
    checks["not_short_wave"] = (wave < 1, round(wave, 2), "hard")

    # 10. transits not piled at data-gap edges (momentum dumps, scattered light)
    m = transit_mask(time, sig.period, sig.t0, sig.duration, pad=1.0)
    gaps = np.where(np.diff(time) > 0.5)[0]
    edges = np.concatenate([time[gaps], time[gaps + 1], [time[0], time[-1]]])
    near = np.min(np.abs(time[m][:, None] - edges[None, :]), axis=1) < 0.3 if m.any() else []
    edge_frac = float(np.mean(near)) if len(near) else 1.0
    checks["not_at_gap_edges"] = (edge_frac < 0.5, round(edge_frac, 2), "soft")

    # 11. centroid shift in vs out of transit (background EB)
    if centroid is not None:
        cs = []
        oot = ~transit_mask(time, sig.period, sig.t0, sig.duration, pad=3.0)
        for c in centroid:
            c = np.asarray(c, float)
            ok = np.isfinite(c)
            a, b = c[m & ok], c[oot & ok]
            if a.size > 3 and b.size > 30:
                cs.append(abs(a.mean() - b.mean()) / (b.std() / np.sqrt(a.size)))
        cshift = float(max(cs)) if cs else np.nan
        checks["centroid<8sig"] = (not (cshift >= MAX_CENTROID_SIGMA), None if np.isnan(cshift) else round(cshift, 2), "hard")
    else:
        checks["centroid<8sig"] = (True, None, "soft")

    # 12. not the same period as a catalogued object within 2 arcmin (contamination)
    hit = None
    for name, p in known_nearby:
        if p and np.isfinite(p):
            for k in (0.5, 1, 2, 3, 1 / 3):
                if abs(sig.period - k * p) / (k * p) < 0.005:
                    hit = name
    checks["no_known_neighbour_match"] = (hit is None, hit, "hard")

    hard_ok = all(v[0] for v in checks.values() if v[2] == "hard")
    return hard_ok, checks
