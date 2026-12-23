"""Signs in Gaia DR3 that a star is really two stars, and the two candidate lists.

The limits were chosen on the training stars of scripts/train_tess.py, where
they mark 29% of the false positives and 2% of the planets. Planets do exist in
double stars, so a sign only moves a candidate to the second list.
"""
from __future__ import annotations

import logging

import pandas as pd

from .neighbours import cone_search

log = logging.getLogger(__name__)

CATALOG = "I/355/gaiadr3"
RADIUS_ARCSEC = 4.0
COLUMNS = {"RUWE": "ruwe", "NSS": "non_single", "RVamp": "rv_amplitude", "RVgof": "rv_misfit", "RVchi2": "rv_constant_probability",
           "RVNper": "rv_visits", "RVtempTeff": "rv_teff"}
MAX_RUWE = 2.0
MAX_RV_AMPLITUDE = 20.0  # km/s
STRONG_SCORE = 0.4       # chosen on the validation and calibration stars
STRONG, WORTH_A_LOOK = "strong", "worth a look"


def fetch_gaia(stars: pd.DataFrame) -> pd.DataFrame:
    """stars: tic, ra, dec. The brightest Gaia source at each position, indexed by tic."""
    table = cone_search(stars, CATALOG, ["Gmag", *COLUMNS], RADIUS_ARCSEC)
    table = table.sort_values("Gmag").drop_duplicates("target").set_index("target")
    return table[list(COLUMNS)].rename(columns=COLUMNS).apply(pd.to_numeric, errors="coerce").astype(float)


def signs(star: pd.Series) -> str:
    """The signs of a second star, or an empty string."""
    # Gaia's own criteria for a velocity that really changes
    velocity_changes = (star["rv_constant_probability"] < 0.01 and star["rv_misfit"] > 4 and star["rv_visits"] >= 10
                        and 3900 <= star["rv_teff"] <= 8000)
    found = {"wobble": star["ruwe"] > MAX_RUWE, "listed as double": star["non_single"] > 0,
             "changing velocity": velocity_changes and star["rv_amplitude"] > MAX_RV_AMPLITUDE}
    return ", ".join(name for name, seen in found.items() if seen)


def add_lists(candidates: pd.DataFrame) -> pd.DataFrame:
    """candidates: tic, ra, dec and maybe model_prob. Adds double_star_signs (None if unknown) and list.

    Strong candidates have a high model score and a Gaia entry without any sign.
    """
    try:
        gaia = fetch_gaia(candidates[["tic", "ra", "dec"]].drop_duplicates("tic"))
    except Exception as e:
        log.warning("Gaia check skipped: %s", e)
        gaia = pd.DataFrame(columns=list(COLUMNS.values()))
    found = [signs(gaia.loc[t]) if t in gaia.index else None for t in candidates["tic"]]
    scores = candidates["model_prob"] if "model_prob" in candidates else [float("nan")] * len(candidates)
    lists = [STRONG if sign == "" and score >= STRONG_SCORE else WORTH_A_LOOK for sign, score in zip(found, scores)]
    out = candidates.assign(double_star_signs=pd.Series(found, index=candidates.index, dtype=object), list=lists)
    return out.sort_values("list", kind="stable")
