"""Pick stars from three pools and fetch their light curves.

recent     newest TESS sectors (TESS-SPOC full-frame-image light curves)
oldest     Year 1, sectors 1-13 (TESS-SPOC FFI)
unsearched faint stars (Tmag 13.5-16), below the QLP search limit, using TGLC
           light curves; still checked against TOI and CTOI lists

Stars are drawn from random sky patches with a fixed seed, so a run can be
repeated. Anything already a TOI, CTOI or known planet is skipped.
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np

log = logging.getLogger(__name__)

TESS_START = dt.date(2018, 7, 25)


def latest_sector_guess(today=None, lag_sectors=2):
    today = today or dt.date.today()
    return int(1 + (today - TESS_START).days / 27.4) - lag_sectors


POOLS = {
    "recent": dict(author="TESS-SPOC", tmag=(9.0, 13.5), sectors=None),
    "oldest": dict(author="TESS-SPOC", tmag=(9.0, 13.5), sectors=range(1, 14)),
    "unsearched": dict(author="TGLC", tmag=(13.5, 16.0), sectors=None),
}


def _random_coord(rng):
    ra = rng.uniform(0, 360)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1)))
    return ra, dec


def draw_targets(pool, n, known, rng, recent_min_sector=None, max_tries=400):
    """Yield (star_dict, LightCurve) for up to n new stars from a pool."""
    import astropy.units as u
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs

    cfg = POOLS[pool]
    if pool == "recent":
        lo = recent_min_sector or latest_sector_guess() - 6
        sectors = set(range(lo, lo + 30))
    else:
        sectors = set(cfg["sectors"]) if cfg["sectors"] else None
    got, tries, seen = 0, 0, set()
    while got < n and tries < max_tries:
        tries += 1
        ra, dec = _random_coord(rng)
        try:
            tic = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=0.15 * u.deg,
                                        catalog="TIC")
        except Exception as e:  # network hiccup
            log.warning("TIC query failed: %s", e)
            continue
        t = tic.to_pandas()
        t = t[(t["objType"] == "STAR") & t["Tmag"].between(*cfg["tmag"])]
        if "lumclass" in t:
            t = t[t["lumclass"].fillna("DWARF") == "DWARF"]
        t = t.sample(frac=1, random_state=int(rng.integers(1e9)))
        for _, row in t.head(3).iterrows():
            tid = int(row["ID"])
            if tid in seen or known.is_known(tid):
                continue
            seen.add(tid)
            try:
                res = lk.search_lightcurve(f"TIC {tid}", author=cfg["author"])
            except Exception as e:
                log.warning("search failed for TIC %s: %s", tid, e)
                continue
            if len(res) == 0:
                continue
            secs = np.array([int(s) for s in res.table["sequence_number"]])
            keep = np.arange(len(res)) if sectors is None else np.where(np.isin(secs, list(sectors)))[0]
            if keep.size == 0:
                continue
            pick = keep[np.argmax(secs[keep])] if pool == "recent" else keep[0]
            try:
                lc = res[int(pick)].download(quality_bitmask="hard")
            except Exception as e:
                log.warning("download failed for TIC %s: %s", tid, e)
                continue
            if lc is None:
                continue
            star = dict(tic=tid, ra=float(row["ra"]), dec=float(row["dec"]),
                        tmag=float(row["Tmag"]), radius=_f(row.get("rad")),
                        mass=_f(row.get("mass")), teff=_f(row.get("Teff")),
                        sector=int(secs[pick]), author=cfg["author"], pool=pool)
            got += 1
            yield star, lc
            break


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def lc_arrays(lc):
    """time, flux, err, quality, centroid (or None) from a lightkurve LightCurve."""
    time = np.asarray(lc.time.value, float)
    flux = np.asarray(lc.flux.value, float)
    err = np.asarray(lc.flux_err.value, float) if "flux_err" in lc.colnames else None
    quality = np.asarray(lc.quality.value if hasattr(lc.quality, "value") else lc.quality) \
        if "quality" in lc.colnames else None
    cen = None
    if "centroid_col" in lc.colnames and "centroid_row" in lc.colnames:
        cen = (np.asarray(lc.centroid_col.value, float), np.asarray(lc.centroid_row.value, float))
    return time, flux, err, quality, cen
