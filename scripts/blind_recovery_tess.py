"""Blind test of the whole hunt: does it rediscover known planets from raw light curves?

Each star of the known-answer test (never used for training) goes through the
same steps as a hunt star: search, vetting checks, pixel check, models. The
steps see brightness, pixels, star size and temperature. The catalogue period,
epoch and label are only used afterwards to mark the answers.

python scripts/blind_recovery_tess.py
python scripts/blind_recovery_tess.py --max-sectors 1 --out results/tess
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
from run_tess_benchmark import choose_tois, score_signals
from tess_hunt.image_model import ImageModel
from tess_hunt.pixels import pixel_check_with_images
from tess_hunt.weighed import load, passes_strict
from tess_hunt.sectors import search_star

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("blind")

PERIOD_TOLERANCE = 0.01
MIN_SNR = 7.1  # the detection limit the hunt itself uses
SHOWN_MODELS = ("boosted_trees", "cnn", "trees_cnn", "vit_classical")
MODEL_SETS = {"kepler": (Path("models/viability"), Path("results/viability/results.json")),
              "tess": (Path("models/tess"), Path("results/tess/results.json"))}


def signal_row(row: dict, sig, rank: int) -> dict:
    """What the models need to know about a signal, with the exact period and epoch."""
    return {**{k: v for k, v in row.items() if k.startswith("chk_")}, **{k: row[k] for k in ("sector", "camera", "ccd", "sectors", "failed", "odd_even_difference")},
            "rank": rank, "period": sig.period, "epoch": sig.t0, "duration": sig.duration, "snr": sig.snr}


def blind_search(job) -> list[dict]:
    tic, files = job
    try:
        with fits.open(next(iter(files.values()))) as h:
            ra, dec = float(h[0].header["RA_OBJ"]), float(h[0].header["DEC_OBJ"])
        star, windows, found = search_star({"tic": tic}, files)
    except Exception as e:
        return [{"tic": tic, "error": str(e)[:120]}]
    base = {"tic": tic, "ra": ra, "dec": dec, "radius": star["radius"], "teff": star["teff"], "windows": json.dumps(windows)}
    return [{**base, **signal_row(row, sig, i), "passed_checks": bool(row["passed"])}
            for i, (row, sig, _) in enumerate(found)] or [base]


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
    if not isinstance(star.get("windows"), str):
        return 0
    phase = (np.array(json.loads(star["windows"])) - truth["epoch"]) / truth["period"]
    return int(np.maximum(np.floor(phase[:, 1]) - np.ceil(phase[:, 0]) + 1, 0).sum())


def mark(signals: pd.DataFrame, answers: pd.DataFrame, out: Path) -> None:
    signals = signals.copy()
    truth = answers.loc[signals["tic"]].reset_index()
    signals["label"] = truth["label"].to_numpy()
    signals["true_period"] = truth["period"].to_numpy()
    records = truth.to_dict("records")
    signals["match"] = [matches(s, t) for s, t in zip(signals.to_dict("records"), records)]
    signals["transits_in_data"] = [observable_transits(s, t) for s, t in zip(signals.to_dict("records"), records)]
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
            stars["found_and_checks_and_tess_trees_cnn_images"] = hit.loc[hit["candidate"] & hit["tess_trees_cnn_images"].eq(True), "tic"].nunique()
            if "weighed" in signals:
                stars["found_and_weighed_model_accepts"] = hit.loc[hit["weighed"].eq(True), "tic"].nunique()
            report[f"{name}_{scope}"] = stars
    if "weighed" in signals:
        unknown = (signals["match"] == "none") | (signals["snr"] < MIN_SNR)
        before = signals["candidate"] & signals["tess_trees_cnn_images"].eq(True)
        report["other_signals_accepted"] = {"before": int((unknown & before).sum()), "weighed": int((unknown & signals["weighed"].eq(True)).sum())}
    (out / "blind_recovery.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def finish(signals: pd.DataFrame, answers: pd.DataFrame, out: Path, paths: dict[int, list[str]], workers: int) -> None:
    """Pixel check, image model and weighed model, then the marking."""
    models_dir, results = MODEL_SETS["tess"]
    weighed = load(models_dir, results.with_name("pixel_vit.json")) if "odd_even_difference" in signals else None
    strict = signals["period"].notna() & signals["failed"].map(passes_strict)
    passed = signals[signals["passed_checks"] | (strict & (weighed is not None))]
    with ThreadPoolExecutor(8) as pool:
        pixels = list(pool.map(lambda r: pixel_check_with_images(r, r["period"], r["epoch"], r["duration"]), passed.to_dict("records")))
    failed = [p["error"] for p, _ in pixels if "error" in p]
    log.info("pixels of %d signals, %d failed: %s", len(pixels), len(failed), failed[:3])
    signals["pixel"] = pd.Series([p["verdict"] for p, _ in pixels], index=passed.index)
    signals["candidate"] = signals["passed_checks"] & (signals["pixel"] != "off_target")
    if weighed is not None:
        score = weighed.score_signals(signals[strict], paths, {i: images for i, (_, images) in zip(passed.index, pixels)}, workers)
        signals["weighed_score"] = score
        signals["weighed"] = signals["weighed_score"] >= weighed.limit
    model = ImageModel(models_dir, results.with_name("pixel_vit.json"))
    known = passed["tess_trees_cnn_score"].notna().to_numpy()
    images = [i for (_, i), k in zip(pixels, known) if k]
    score = pd.Series(model.combine(passed.loc[known, "tess_trees_cnn_score"], images), index=passed.index[known])
    signals["tess_trees_cnn_images_score"] = score
    signals["tess_trees_cnn_images"] = signals["tess_trees_cnn_images_score"] >= model.threshold
    signals.to_csv(out / "blind_recovery.csv", index=False)
    mark(signals, answers, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--koi-catalog", type=Path, default=Path("data/splits/koi_catalog_raw.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/tess/multi_sector"))
    ap.add_argument("--mark-only", action="store_true", help="mark the saved answers again")
    ap.add_argument("--reuse-search", action="store_true", help="repeat only the steps that need pixels")
    ap.add_argument("--max-sectors", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    answers = choose_tois(a.cache / "catalogs", a.koi_catalog, a.per_class, seed=0).set_index("tic")
    if a.mark_only:
        mark(pd.read_csv(a.out / "blind_recovery.csv"), answers, a.out)
        return
    folder, sectors = a.cache / "lightcurves", nearest_sectors(a.cache / "lightcurves")
    jobs = [(int(t), {s: str(next(folder.glob(f"*_{t:016d}-s{s:04d}_*"))) for s in sorted(sectors[t])[:a.max_sectors]})
            for t in answers.index if t in sectors]
    paths = {tic: list(files.values()) for tic, files in jobs}
    if a.reuse_search:
        finish(pd.read_csv(a.out / "blind_recovery.csv"), answers, a.out, paths, a.workers)
        return
    log.info("%d stars, up to %d sectors each", len(jobs), a.max_sectors)
    with ProcessPoolExecutor(a.workers) as pool:
        signals = pd.DataFrame([r for rows in pool.map(blind_search, jobs, chunksize=2) for r in rows])
    signals["passed_checks"] = signals["passed_checks"].eq(True)
    log.info("search done, %d signals, %d pass the light-curve checks", signals["period"].notna().sum(), signals["passed_checks"].sum())

    signals.to_csv(a.out / "blind_recovery.csv", index=False)  # kept even if the next steps fail
    usable = signals[signals["period"].notna()]
    done = score_signals(usable, paths,
                         {name: models for name, (models, _) in MODEL_SETS.items()}, a.workers)
    for name, (_, results) in MODEL_SETS.items():
        arms, scores = json.loads(results.read_text())["arms"], done[name]
        for arm in SHOWN_MODELS:
            threshold = arms[arm].get("ensemble", arms[arm])["threshold"]
            signals[f"{name}_{arm}"] = scores[arm] >= threshold
            signals[f"{name}_{arm}_score"] = scores[arm]
    signals.to_csv(a.out / "blind_recovery.csv", index=False)
    finish(signals, answers, a.out, paths, a.workers)


if __name__ == "__main__":
    main()
