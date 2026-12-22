"""Blind test of the whole hunt: does it rediscover known planets from raw light curves?

Each star of the known-answer test (never used for training) goes through the
same steps as a hunt star: one sector, search, vetting checks, pixel check,
models. The steps see brightness, pixels, star size and temperature. The
catalogue period, epoch and label are only used afterwards to mark the answers.

python scripts/blind_recovery_tess.py
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from check_pixels_tess import nearest_sectors
from run_tess_benchmark import choose_tois, load_inputs, score
from tess_hunt.mast_fast import read_lc
from tess_hunt.pipeline import process
from tess_hunt.pixels import pixel_check

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("blind")

PERIOD_TOLERANCE = 0.01
MIN_SNR = 7.1  # the detection limit the hunt itself uses
SHOWN_MODELS = ("boosted_trees", "cnn", "trees_cnn", "vit_classical")
MODEL_SETS = {"kepler": (Path("models/viability"), Path("results/viability/results.json")),
              "tess": (Path("models/tess"), Path("results/tess/results.json"))}


def blind_search(job) -> list[dict]:
    tic, path, sector = job
    try:
        time, flux, quality, centroid, header = read_lc(path, "TESS-SPOC")
        with fits.open(path) as h:
            ra, dec = float(h[0].header["RA_OBJ"]), float(h[0].header["DEC_OBJ"])
        found = process({"tic": tic, "sector": sector, "radius": header["radius"]}, time, flux, quality, centroid)
    except Exception as e:
        return [{"tic": tic, "sector": sector, "error": str(e)[:120]}]
    span = float(np.nanmax(time) - np.nanmin(time))
    base = {"tic": tic, "sector": sector, "path": str(path), "ra": ra, "dec": dec, "span": span,
            "start": float(np.nanmin(time)), **header}
    return [{**base, "rank": i, "period": sig.period, "epoch": sig.t0, "duration": sig.duration, "snr": sig.snr,
             "passed_checks": bool(row["passed"]), "failed": row["failed"]} for i, (row, sig, _) in enumerate(found)] or [base]


def matches(signal, truth) -> str:
    """exact, alias (half or double the period) or none; the transit time must agree too."""
    if not np.isfinite(signal["period"]):
        return "none"
    for ratio, name in ((1, "exact"), (0.5, "alias"), (2, "alias")):
        period = ratio * truth["period"]
        if abs(signal["period"] / period - 1) < PERIOD_TOLERANCE:
            shorter = min(period, truth["period"])  # the catalogue period: rounding in the found one adds up over years
            gap = (signal["epoch"] - truth["epoch"] + shorter / 2) % shorter - shorter / 2
            drift = 0.1 if abs(signal["epoch"] - truth["epoch"]) > 100 else 0.0
            if abs(gap) < max(truth["duration"], signal["duration"]) + drift:
                return name
    return "none"


def observable_transits(star, truth) -> int:
    first = np.ceil((star["start"] - truth["epoch"]) / truth["period"])
    last = np.floor((star["start"] + star["span"] - truth["epoch"]) / truth["period"])
    return int(max(last - first + 1, 0))


def mark(signals: pd.DataFrame, answers: pd.DataFrame, out: Path) -> None:
    signals = signals.copy()
    truth = answers.loc[signals["tic"]].reset_index()
    signals["label"] = truth["label"].to_numpy()
    signals["true_period"] = truth["period"].to_numpy()
    records = truth.to_dict("records")
    signals["match"] = [matches(s, t) for s, t in zip(signals.to_dict("records"), records)]
    signals["transits_in_data"] = [observable_transits(s, t) if np.isfinite(s.get("span", np.nan)) else 0
                                   for s, t in zip(signals.to_dict("records"), records)]
    signals.to_csv(out / "blind_recovery_marked.csv", index=False)

    report = {}
    for name, label in (("planets", 1), ("false_positives", 0)):
        group = signals[signals["label"] == label]
        for scope, part in (("all", group), ("at_least_2_transits", group[group["transits_in_data"] >= 2])):
            hit = part[(part["match"] != "none") & (part["snr"] >= MIN_SNR)]
            stars = {"stars": part["tic"].nunique(), "signal_found": hit["tic"].nunique(),
                     "found_exact_period": hit.loc[hit["match"] == "exact", "tic"].nunique(),
                     "found_and_passes_all_checks": hit.loc[hit["candidate"], "tic"].nunique()}
            for arm in (f"{name}_{arm}" for name in MODEL_SETS for arm in SHOWN_MODELS):
                stars[f"found_and_{arm}_says_planet"] = hit.loc[hit[arm].eq(True), "tic"].nunique()
                stars[f"found_and_checks_and_{arm}"] = hit.loc[hit["candidate"] & hit[arm].eq(True), "tic"].nunique()
            report[f"{name}_{scope}"] = stars
    (out / "blind_recovery.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--koi-catalog", type=Path, default=Path("data/splits/koi_catalog_raw.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/tess"))
    ap.add_argument("--mark-only", action="store_true", help="mark the saved answers again")
    a = ap.parse_args()

    answers = choose_tois(a.cache / "catalogs", a.koi_catalog, a.per_class, seed=0).set_index("tic")
    if a.mark_only:
        mark(pd.read_csv(a.out / "blind_recovery.csv"), answers, a.out)
        return
    folder, sectors = a.cache / "lightcurves", nearest_sectors(a.cache / "lightcurves")
    jobs = [(int(t), next(folder.glob(f"*_{t:016d}-s{min(sectors[t]):04d}_*")), min(sectors[t])) for t in answers.index if t in sectors]
    log.info("%d stars, earliest sector each", len(jobs))
    with ProcessPoolExecutor(a.workers) as pool:
        signals = pd.DataFrame([r for rows in pool.map(blind_search, jobs, chunksize=2) for r in rows])
    signals["passed_checks"] = signals["passed_checks"].eq(True)
    log.info("search done, %d signals, %d pass the light-curve checks", signals["period"].notna().sum(), signals["passed_checks"].sum())

    passed = signals[signals["passed_checks"]]
    with ThreadPoolExecutor(3) as pool:
        verdicts = list(pool.map(lambda r: pixel_check(r, r["period"], r["epoch"], r["duration"])["verdict"], passed.to_dict("records")))
    signals["pixel"] = pd.Series(verdicts, index=passed.index)
    signals["candidate"] = signals["passed_checks"] & (signals["pixel"] != "off_target")

    usable = signals[signals["period"].notna()].copy()
    usable["row"] = usable.index
    done = {name: [] for name in MODEL_SETS}
    for rank, group in usable.groupby("rank"):  # load_inputs takes one signal per star
        rows, inputs = load_inputs(group, {r.tic: [r.path] for r in group.itertuples()}, a.workers)
        for name, (models, _) in MODEL_SETS.items():
            done[name].append(pd.DataFrame(score(inputs, models, [0, 1, 2]), index=rows["row"]))
    for name, (_, results) in MODEL_SETS.items():
        arms, scores = json.loads(results.read_text())["arms"], pd.concat(done[name])
        for arm in SHOWN_MODELS:
            threshold = arms[arm].get("ensemble", arms[arm])["threshold"]
            signals[f"{name}_{arm}"] = scores[arm] >= threshold
            signals[f"{name}_{arm}_score"] = scores[arm]

    signals.drop(columns="path").to_csv(a.out / "blind_recovery.csv", index=False)
    mark(signals, answers, a.out)


if __name__ == "__main__":
    main()
