"""Could a star next to the target cause the dip?

The TESS Input Catalog lists every Gaia star with its TESS brightness. A
neighbour that disappears completely can dim the target's light curve by at
most its share of the light, so faint or distant neighbours can be ruled out.
"""
from __future__ import annotations

import logging
import time as clock

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SERVER = "vizier.cfa.harvard.edu"
CATALOG = "IV/39/tic82"
RADIUS_ARCSEC = 63.0    # three TESS pixels
APERTURE_ARCSEC = 21.0  # light of a star this close is taken as fully inside the aperture
PSF_ARCSEC = 18.0       # sigma of the fall-off beyond it
BATCH = 25
ATTEMPTS = 3


def cone_search(stars: pd.DataFrame, catalog: str, columns: list[str], radius_arcsec: float) -> pd.DataFrame:
    """stars: tic, ra, dec. Every catalogue entry near one of them, with the star's tic as "target"."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    vizier = Vizier(columns=columns, row_limit=-1, timeout=180)
    vizier.VIZIER_SERVER = SERVER
    tables = []
    for start in range(0, len(stars), BATCH):
        part = stars.iloc[start:start + BATCH].reset_index(drop=True)
        where = SkyCoord(part["ra"].to_numpy() * u.deg, part["dec"].to_numpy() * u.deg)
        for attempt in range(ATTEMPTS):
            try:
                found = vizier.query_region(where, radius=radius_arcsec * u.arcsec, catalog=catalog)
                break
            except Exception as e:
                log.warning("%s query failed: %s", catalog, e)
                if attempt == ATTEMPTS - 1:
                    raise
                clock.sleep(5 * (attempt + 1))
        if found:
            table = found[0].to_pandas()
            tables.append(table.assign(target=part["tic"].to_numpy()[table["_q"].to_numpy(int) - 1]))
    if not tables:
        raise LookupError(f"no stars found in {catalog}")
    return pd.concat(tables, ignore_index=True)


def fetch_neighbours(stars: pd.DataFrame) -> pd.DataFrame:
    """stars: tic, ra, dec. Returns target, neighbour, distance (arcsec) and tmag, the target itself included."""
    table = cone_search(stars, CATALOG, ["TIC", "Tmag", "Disp", "_r"], RADIUS_ARCSEC)
    real = ~table["Disp"].astype(str).str.strip().isin(["DUPLICATE", "ARTIFACT"])
    table = table[real | table["TIC"].astype("int64").isin(stars["tic"])]
    return pd.DataFrame({"target": table["target"], "neighbour": table["TIC"].astype("int64"), "distance": table["_r"].astype(float),
                         "tmag": pd.to_numeric(table["Tmag"], errors="coerce")}).reset_index(drop=True)


def deepest_neighbour_dip(target: int, field: pd.DataFrame) -> float:
    """The dip in the target's light curve if the worst neighbour vanished completely; NaN if unknown."""
    own = field.loc[field["neighbour"] == target, "tmag"]
    if own.empty or not np.isfinite(own.iloc[0]):
        return np.nan
    others = field[(field["neighbour"] != target) & field["tmag"].notna()]
    share = 10 ** (-0.4 * (others["tmag"] - own.iloc[0]))
    beyond = np.maximum(others["distance"] - APERTURE_ARCSEC, 0)
    return float((share * np.exp(-0.5 * (beyond / PSF_ARCSEC) ** 2)).max()) if len(others) else 0.0


def add_neighbour_check(signals: pd.DataFrame) -> pd.DataFrame:
    """signals: tic, ra, dec, depth_ppm. Adds neighbour_dip_ppm and neighbour_ruled_out (empty if unknown)."""
    try:
        field = fetch_neighbours(signals[["tic", "ra", "dec"]].drop_duplicates("tic"))
        dips = [1e6 * deepest_neighbour_dip(t, field[field["target"] == t]) for t in signals["tic"]]
    except Exception as e:
        log.warning("neighbour check skipped: %s", e)
        dips = [np.nan] * len(signals)
    out = signals.assign(neighbour_dip_ppm=dips)
    ruled_out = (out["neighbour_dip_ppm"] < out["depth_ppm"]).astype(object)
    return out.assign(neighbour_ruled_out=ruled_out.where(out["neighbour_dip_ppm"].notna(), None))
