"""Fast target selection with batched MAST queries.

lightkurve.search_lightcurve can take minutes per star; one batched
Observations.query_criteria call covers ~100 stars in about a second.
"""
from __future__ import annotations

import logging
import re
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
LISTS = "https://archive.stsci.edu/hlsps/tess-spoc/download_scripts/"
LIGHT_CURVE = re.compile(r"uri=(mast:\S+?tess_phot_(\d{16})-s\d{4}_tess_v1_lc\.fits)'")
LIST_PIECE = 10_000  # bytes, some 30 stars
LISTS_AT_ONCE = 8
MIN_ATTEMPTS = 60
DOWNLOADS_AT_ONCE = 8
PROV = {"TESS-SPOC": "TESS-SPOC", "TGLC": "TGLC", "QLP": "QLP"}


def estimated_radius(row) -> float | None:
    """Solar radii from colour, brightness and distance, or None if one of them is missing.

    Surface brightness relation of Kervella et al. 2004. On 7,965 searched stars with a listed
    radius, 90% of the estimates are between 5% below and 14% above it. Of 385 searched stars without one, at least 203 come out above 3 solar radii.
    """
    v, k, distance = (_f(row.get(name)) for name in ("Vmag", "Kmag", "d"))
    if None in (v, k, distance):
        return None
    diameter_mas = 10 ** (0.0755 * (v - k) + 0.5170 - 0.2 * k)
    return 0.1075 * diameter_mas * distance


def tic_stars(table, pool, known) -> dict[int, dict]:
    """The dwarfs of a TIC table in the pool's magnitude range, without known objects."""
    lo, hi = POOLS[pool]["tmag"]
    table = table[(table["objType"] == "STAR") & table["Tmag"].between(lo, hi)]
    if "lumclass" in table:
        table = table[table["lumclass"].fillna("DWARF") == "DWARF"]
    if "radius" in POOLS[pool]:
        table = table[table["rad"].astype(float).between(*POOLS[pool]["radius"])]
    return {int(r["ID"]): dict(tic=int(r["ID"]), ra=float(r["ra"]), dec=float(r["dec"]), tmag=float(r["Tmag"]), radius=_f(r.get("rad")) or estimated_radius(r),
                               mass=_f(r.get("mass")), teff=_f(r.get("Teff")), pool=pool, author=POOLS[pool]["author"])
            for _, r in table.iterrows() if not known.is_known(int(r["ID"]))}


def candidate_stars(pool, known, rng, want=200, patch_deg=0.1, per_patch=15):
    """Stars from random sky patches."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs

    stars = {}
    for _ in range(max(MIN_ATTEMPTS, want)):
        if len(stars) >= want:
            break
        ra, dec = _random_coord(rng)
        try:
            t = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=patch_deg * u.deg,
                                      catalog="TIC").to_pandas()
        except Exception as e:
            log.warning("TIC query failed: %s", e)
            continue
        found = tic_stars(t.sample(frac=1, random_state=int(rng.integers(1e9))), pool, known)
        stars.update(list(found.items())[:per_patch])
        log.info("%s patch: %d stars so far", pool, len(stars))
    return stars


def _get(url, **headers):
    for attempt in range(QUERY_ATTEMPTS):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == QUERY_ATTEMPTS - 1:
                raise
            log.warning("%s: %s", url, e)
            time.sleep(5 * (attempt + 1))


def spoc_sectors() -> list[int]:
    """Sectors with TESS-SPOC light curves, oldest first. Numbers above 200 are multi-sector products."""
    found = {int(s) for s in re.findall(r"_s(\d{4})_tess_v1_dl-lc\.sh", _get(LISTS).text)}
    return sorted(s for s in found if s <= 200)


def seen_often(stars: dict[int, dict], pool: dict) -> dict[int, dict]:
    """The stars with enough sectors for the pool."""
    sectors = {}
    for tic, sector, _ in products(stars, pool["author"]):
        if sector <= 200:
            sectors.setdefault(tic, set()).add(sector)
    return {t: s for t, s in stars.items() if len(sectors.get(t, ())) >= pool["n_sectors"]}


def stars_from_lists(pool, sectors, n, known, rng) -> list[dict]:
    """n random stars from the file lists of the given sectors, each with its sector and light curve.

    A list has some 160,000 lines, so only small random pieces of it are read.
    """
    from astroquery.mast import Catalogs

    out, sizes = {}, {}
    for _ in range(max(MIN_ATTEMPTS, n)):
        if len(out) >= n:
            break
        files = {}
        for sector in rng.choice(sectors, size=LISTS_AT_ONCE):
            url = f"{LISTS}hlsp_tess-spoc_tess_phot_s{sector:04d}_tess_v1_dl-lc.sh"
            if sector not in sizes:
                sizes[sector] = int(_get(url, Range="bytes=0-0").headers["Content-Range"].split("/")[1])
            start = int(rng.integers(0, max(1, sizes[sector] - LIST_PIECE)))
            lines = _get(url, Range=f"bytes={start}-{start + LIST_PIECE - 1}").text
            files.update({int(m[2]): (int(sector), m[1]) for m in LIGHT_CURVE.finditer(lines)})
        try:
            table = Catalogs.query_criteria(catalog="Tic", ID=[str(t) for t in files]).to_pandas()
        except Exception as e:
            log.warning("TIC query failed: %s", e)
            continue
        found = tic_stars(table, pool, known)
        if "n_sectors" in POOLS[pool]:
            found = seen_often(found, POOLS[pool])
        for tic, star in found.items():
            out.setdefault(tic, {**star, "sector": files[tic][0], "url": files[tic][1]})
        log.info("%s: %d of %d stars", pool, min(len(out), n), n)
    tics = list(out)
    rng.shuffle(tics)
    return [out[t] for t in tics[:n]]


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
            if str(x["dataURL"]).endswith("lc.fits"):  # multi-sector reports carry the number of a single sector
                rows.append((int(str(x["target_name"]).strip()), int(x["sequence_number"]), str(x["dataURL"])))
    return rows


def choose(stars, rows, n, rng):
    """n random stars that have a light curve, each with its newest one."""
    newest = {}
    for tic, sector, url in rows:
        if tic in stars and url.endswith(".fits") and sector <= 200:
            newest[tic] = max(newest.get(tic, (0, "")), (sector, url))
    tics = list(newest)
    rng.shuffle(tics)
    return [{**stars[t], "sector": newest[t][0], "url": newest[t][1]} for t in tics[:n]]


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
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as ex:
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
        elif author == "QLP":
            time = np.asarray(d["TIME"], float)
            flux = np.asarray(d["SAP_FLUX"], float)
            q = np.asarray(d["QUALITY"]) != 0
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
