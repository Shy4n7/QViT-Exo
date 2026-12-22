"""Fast target selection with batched MAST queries.

lightkurve.search_lightcurve can take minutes per star; one batched
Observations.query_criteria call covers ~100 stars in about a second.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

from .catalogs import write_atomic
from .targets import POOLS, _random_coord

log = logging.getLogger(__name__)
DL = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
QUERY_ATTEMPTS = 4
PROV = {"TESS-SPOC": "TESS-SPOC", "TGLC": "TGLC"}


def candidate_stars(pool, known, rng, want=200, patch_deg=0.1, max_patches=60):
    """Random sky patches -> TIC dwarfs in the pool's magnitude range, minus known objects."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs

    lo, hi = POOLS[pool]["tmag"]
    stars = {}
    for _ in range(max_patches):
        if len(stars) >= want:
            break
        ra, dec = _random_coord(rng)
        try:
            t = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=patch_deg * u.deg,
                                      catalog="TIC").to_pandas()
        except Exception as e:
            log.warning("TIC query failed: %s", e)
            continue
        t = t[(t["objType"] == "STAR") & t["Tmag"].between(lo, hi)]
        if "lumclass" in t:
            t = t[t["lumclass"].fillna("DWARF") == "DWARF"]
        t = t.sample(frac=1, random_state=int(rng.integers(1e9))).head(15)
        log.info("%s patch: %d stars so far", pool, len(stars))
        for _, r in t.iterrows():
            tid = int(r["ID"])
            if known.is_known(tid):
                continue
            stars[tid] = dict(tic=tid, ra=float(r["ra"]), dec=float(r["dec"]), tmag=float(r["Tmag"]),
                              radius=_f(r.get("rad")), mass=_f(r.get("mass")), teff=_f(r.get("Teff")),
                              pool=pool, author=POOLS[pool]["author"])
    return stars


def products(stars, author):
    from astroquery.mast import Observations
    ids = [str(t) for t in stars]
    rows = []
    for i in range(0, len(ids), 100):
        for attempt in range(QUERY_ATTEMPTS):
            try:
                r = Observations.query_criteria(obs_collection="HLSP", provenance_name=PROV[author],
                                                target_name=ids[i:i + 100])
                break
            except Exception as e:
                log.warning("product query failed: %s", e)
                time.sleep(5 * (attempt + 1))
        else:
            log.error("no product list for %d stars", len(ids[i:i + 100]))
            continue
        for x in r:
            rows.append((int(str(x["target_name"]).strip()), int(x["sequence_number"]), str(x["dataURL"])))
    return rows


def choose(pool, stars, rows, n, rng, recent_window=6):
    by = {}
    for tic, sec, url in rows:
        # sequence numbers above 200 are multi-sector products, not single sectors
        if tic in stars and url.endswith(".fits") and sec <= 200:
            by.setdefault(tic, []).append((sec, url))
    if not by:
        return [], None
    if pool == "recent":
        newest = max(s for v in by.values() for s, _ in v)
        lo = newest - recent_window
        pick = {t: max(v) for t, v in by.items() if max(v)[0] >= lo}
        info = f"sectors {lo}-{newest}"
    elif pool == "oldest":
        pick = {t: min(v) for t, v in by.items() if min(v)[0] <= 13}
        info = "sectors 1-13"
    else:
        pick = {t: max(v) for t, v in by.items()}
        info = "any sector"
    tics = list(pick)
    rng.shuffle(tics)
    out = []
    for t in tics[:n]:
        s = dict(stars[t]); s["sector"], s["url"] = pick[t]
        out.append(s)
    return out, info


def with_more_sectors(picked, rows, limit):
    """One entry per file: the picked sector of each star, then its nearest other sectors."""
    others = {}
    for tic, sector, url in rows:
        if url.endswith(".fits") and sector <= 200:
            others.setdefault(tic, {})[sector] = url
    out = []
    for star in picked:
        found = {**others.get(star["tic"], {}), star["sector"]: star["url"]}
        nearest = sorted(found, key=lambda s: abs(s - star["sector"]))[:limit]
        out += [{**star, "file_sector": s, "url": found[s]} for s in nearest]
    return out


def download(stars, cache):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)

    def one(s):
        p = cache / s["url"].split("/")[-1]
        if not p.exists():
            r = requests.get(DL + s["url"], timeout=180)
            r.raise_for_status()
            write_atomic(p, r.content)
        return s, p

    ok = []
    with ThreadPoolExecutor(4) as ex:
        for fut in [ex.submit(one, s) for s in stars]:
            try:
                ok.append(fut.result())
            except Exception as e:
                log.warning("download failed: %s", e)
    return ok


def read_lc(path, author):
    """time, flux, quality, centroid(or None), header-star-info."""
    with fits.open(path) as h:
        d, hd = h[1].data, h[0].header
        if author == "TGLC":
            time = np.asarray(d["time"], float)
            flux = np.asarray(d["cal_aper_flux"], float)
            q = (np.asarray(d["TESS_flags"]) != 0) | (np.asarray(d["TGLC_flags"]) != 0)
            cen = None
        else:
            time = np.asarray(d["TIME"], float)
            flux = np.asarray(d["PDCSAP_FLUX"], float)
            q = np.asarray(d["QUALITY"]) != 0
            cen = (np.asarray(d["MOM_CENTR1"], float), np.asarray(d["MOM_CENTR2"], float))
        info = dict(radius=_f(hd.get("RADIUS")), teff=_f(hd.get("TEFF")), camera=hd.get("CAMERA"), ccd=hd.get("CCD"))
    return time, flux, q.astype(int), cen, info


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def stars_from_sector(sector, pool, n, known, rng, author="TESS-SPOC"):
    """Pick stars straight from one sector's light-curve list (used for the newest sector)."""
    from astroquery.mast import Catalogs, Observations

    r = Observations.query_criteria(obs_collection="HLSP", provenance_name=PROV[author],
                                    sequence_number=sector)
    urls = {int(str(x["target_name"]).strip()): str(x["dataURL"]) for x in r
            if str(x["dataURL"]).endswith(".fits")}
    tics = [t for t in urls if not known.is_known(t)]
    rng.shuffle(tics)
    lo, hi = POOLS[pool]["tmag"]
    out = []
    for i in range(0, min(len(tics), 3000), 300):
        cat = Catalogs.query_criteria(catalog="Tic", ID=tics[i:i + 300]).to_pandas()
        cat = cat[(cat["objType"] == "STAR") & cat["Tmag"].between(lo, hi)]
        if "lumclass" in cat:
            cat = cat[cat["lumclass"].fillna("DWARF") == "DWARF"]
        for _, c in cat.iterrows():
            t = int(c["ID"])
            out.append(dict(tic=t, ra=float(c["ra"]), dec=float(c["dec"]), tmag=float(c["Tmag"]),
                            radius=_f(c.get("rad")), mass=_f(c.get("mass")), teff=_f(c.get("Teff")),
                            pool=pool, author=author, sector=sector, url=urls[t]))
            if len(out) >= n:
                return out
    return out
