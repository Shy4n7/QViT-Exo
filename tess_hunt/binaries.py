"""Signs in Gaia DR3 that a star is really two stars, known eclipsing double stars, and the candidate lists.

The limits were chosen on the training stars of scripts/train_tess.py, where
they mark 29% of the false positives and 2% of the planets. Planets do exist in
double stars, so a sign only moves a candidate to the second list. A candidate
that is a known eclipsing double star, or whose dips do not come back in other
sectors, is ruled out.
"""
from __future__ import annotations

import logging

import pandas as pd

from .neighbours import cone_search
from .repeat import MIN_DEPTH_KEPT

log = logging.getLogger(__name__)

CATALOG = "I/355/gaiadr3"
RADIUS_ARCSEC = 4.0
COLUMNS = {"RUWE": "ruwe", "NSS": "non_single", "RVamp": "rv_amplitude", "RVgof": "rv_misfit", "RVchi2": "rv_constant_probability",
           "RVNper": "rv_visits", "RVtempTeff": "rv_teff"}
MAX_RUWE = 2.0
MAX_RV_AMPLITUDE = 20.0  # km/s
STRONG_SCORE = 0.5       # chosen on the validation and calibration stars
STRONG, WORTH_A_LOOK, RULED_OUT = "strong", "worth a look", "ruled out"
NO_SIGNS, NOT_KNOWN = "none seen", "no"  # in words, because a CSV file cannot tell an empty text from a check that failed

VARIABLES = "B/vsx/vsx"  # the TESS eclipsing binary catalogue (J/ApJS/258/16) also lists many planets
SAME_STAR_ARCSEC, LIGHT_ARCSEC = 4.0, 63.0  # three pixels can still add light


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


def fetch_eclipsing(stars: pd.DataFrame) -> pd.DataFrame:
    """stars: tic, ra, dec. Eclipsing double stars of the variable star index around them: target, distance (arcsec), name, period."""
    try:
        table = cone_search(stars, VARIABLES, ["_r", "Name", "Period", "Type"], LIGHT_ARCSEC)
    except LookupError:
        return pd.DataFrame(columns=["target", "distance", "name", "period"])
    kinds = table["Type"].astype(str)
    table = table[kinds.str.startswith("E") & ~kinds.str.contains("EP|BD")]  # transiting planets and brown dwarfs
    return pd.DataFrame({"target": table["target"], "distance": table["_r"].astype(float), "name": table["Name"].astype(str).str.strip(),
                         "period": pd.to_numeric(table["Period"], errors="coerce").astype(float)})


def known_eclipsing(candidate: pd.Series, eclipsing: pd.DataFrame) -> str:
    """The name of the known double star that explains the dips, or an empty string."""
    near = eclipsing[eclipsing["target"] == candidate["tic"]]
    same_period = sum((near["period"] / candidate["period"] / ratio - 1).abs() < 0.005 for ratio in (0.5, 2 / 3, 1, 2)) > 0
    explains = near[(near["distance"] <= SAME_STAR_ARCSEC) | same_period]
    return explains["name"].iloc[0] if len(explains) else ""


def add_lists(candidates: pd.DataFrame) -> pd.DataFrame:
    """candidates: tic, ra, dec, period and maybe model_prob, repeats and depth_kept. Adds double_star_signs and known_double_star (None if unknown), and list.

    Strong candidates have a high model score, a Gaia entry without any sign, and dips that do not mostly vanish in other sectors,
    even if those sectors are too weak to rule the candidate out.
    """
    try:
        gaia = fetch_gaia(candidates[["tic", "ra", "dec"]].drop_duplicates("tic"))
    except Exception as e:
        log.warning("Gaia check skipped: %s", e)
        gaia = pd.DataFrame(columns=list(COLUMNS.values()))
    found = [signs(gaia.loc[t]) if t in gaia.index else None for t in candidates["tic"]]
    scores = candidates["model_prob"] if "model_prob" in candidates else [float("nan")] * len(candidates)
    try:
        eclipsing = fetch_eclipsing(candidates[["tic", "ra", "dec"]].drop_duplicates("tic"))
        known = [known_eclipsing(row, eclipsing) for _, row in candidates.iterrows()]
    except Exception as e:
        log.warning("known double star check skipped: %s", e)
        known = [None] * len(candidates)
    back = candidates["repeats"] if "repeats" in candidates else [None] * len(candidates)
    kept = pd.to_numeric(candidates["depth_kept"], errors="coerce") if "depth_kept" in candidates else [float("nan")] * len(candidates)
    vanishes = [share < MIN_DEPTH_KEPT and again is not True for share, again in zip(kept, back)]
    lists = [RULED_OUT if star or again is False else STRONG if sign == "" and score >= STRONG_SCORE and not gone else WORTH_A_LOOK
             for sign, score, star, again, gone in zip(found, scores, known, back, vanishes)]
    out = candidates.assign(double_star_signs=pd.Series([NO_SIGNS if sign == "" else sign for sign in found], index=candidates.index, dtype=object),
                            known_double_star=pd.Series([NOT_KNOWN if name == "" else name for name in known], index=candidates.index, dtype=object), list=lists)
    return out.sort_values("list", kind="stable", key=lambda names: names.map([STRONG, WORTH_A_LOOK, RULED_OUT].index))
