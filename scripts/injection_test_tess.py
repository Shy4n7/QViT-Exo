"""How small a planet can the hunt find? Hides artificial planets in real light curves and searches for them.

The stars are planet hosts of the TESS test set, with their real transits cut
out. The pixel check is left out, because the images do not contain the planet.

python scripts/injection_test_tess.py
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from blind_recovery_tess import MIN_SNR, matches
from check_pixels_tess import nearest_sectors
from run_tess_benchmark import score_signals
from tess_hunt.inject import RSUN_PER_REARTH, orbit_in_stellar_radii, write_with_planet
from tess_hunt.mast_fast import read_lc
from tess_hunt.sectors import search_star

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("injection")

RADII, PERIODS = (0.8, 12.0), (1.0, 13.0)  # Earth radii and days, both log-uniform
RADIUS_BINS, PERIOD_BINS = (0.8, 1.5, 2.5, 4.0, 7.0, 12.0), (1.0, 4.0, 13.0)
MAX_IMPACT = 0.9


def hide_and_search(job) -> dict:
    number, row, files, folder = job
    rng = np.random.default_rng(number)
    radius, period = (float(np.exp(rng.uniform(*np.log(limits)))) for limits in (RADII, PERIODS))
    start = read_lc(next(iter(files.values())), "TESS-SPOC")[0]
    orbit, impact = orbit_in_stellar_radii(period, row["radius"]), float(rng.uniform(0, MAX_IMPACT))
    planet = {"period": period, "t0": float(np.nanmin(start) + rng.uniform(0, period)), "planet_ratio": radius * RSUN_PER_REARTH / row["radius"],
              "orbit": orbit, "impact": impact}
    truth = {"period": period, "epoch": planet["t0"], "duration": period / np.pi * np.arcsin(min(1.0, np.sqrt(1 - impact ** 2) / orbit))}
    out = {"number": number, "tic": row["tic"], "radius_earth": radius, "impact": impact, "true_period": period, "found": False, "passed_checks": False}
    paths = {sector: str(Path(folder) / f"{number}_s{sector:04d}.fits") for sector in files}
    try:
        for sector, path in files.items():
            write_with_planet(Path(path), Path(paths[sector]), row, planet)
        star, _, results = search_star({"tic": row["tic"]}, paths)
    except Exception as e:
        return {**out, "error": str(e)[:120]}
    hits = [(r, s) for r, s, _ in results if s.snr >= MIN_SNR and matches({"period": s.period, "epoch": s.t0, "duration": s.duration}, truth) != "none"]
    if not hits:
        return out
    r, s = max(hits, key=lambda hit: hit[0]["passed"])
    return {**out, "found": True, "passed_checks": bool(r["passed"]), "failed": r["failed"], "snr": s.snr, "period": s.period, "epoch": s.t0,
            "duration": s.duration, "radius": star["radius"], "teff": star["teff"], "paths": list(paths.values())}


def table(done: pd.DataFrame) -> list[dict]:
    size, orbit = pd.cut(done["radius_earth"], RADIUS_BINS), pd.cut(done["true_period"], PERIOD_BINS)
    return [{"radius_earth": [r.left, r.right], "period_days": [p.left, p.right], "planets": len(g), "found": int(g["found"].sum()),
             "passed_checks": int(g["passed_checks"].sum()), "accepted": int(g["accepted"].sum())}
            for (r, p), g in done.groupby([size, orbit], observed=True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-star", type=int, default=2)
    ap.add_argument("--max-sectors", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stars", type=int, default=None, help="use only the first stars, for a quick trial")
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--results", type=Path, default=Path("results/tess"))
    ap.add_argument("--models", type=Path, default=Path("models/tess"))
    a = ap.parse_args()

    signals = pd.read_csv(a.results / "signals.csv")
    hosts = signals[(signals["split"] == "test") & (signals["label"] == 1) & (signals["radius"] > 0)].head(a.stars)
    folder, sectors = a.cache / "lightcurves", nearest_sectors(a.cache / "lightcurves")
    with tempfile.TemporaryDirectory() as temp:
        jobs = []
        for row in hosts.to_dict("records"):
            files = {s: str(next(folder.glob(f"*_{row['tic']:016d}-s{s:04d}_*"))) for s in sorted(sectors[row["tic"]])[:a.max_sectors]}
            jobs += [(len(jobs) + i, row, files, temp) for i in range(a.per_star)]
        log.info("%d artificial planets in %d stars", len(jobs), len(hosts))
        done = []
        with ProcessPoolExecutor(a.workers) as pool:
            for result in pool.map(hide_and_search, jobs):
                done.append(result)
                if len(done) % 50 == 0:
                    log.info("%d of %d", len(done), len(jobs))
        done = pd.DataFrame(done)
        done.drop(columns="paths").to_csv(a.results / "injection.csv", index=False)
        passed = done[done["passed_checks"]].assign(rank=0, tic=lambda d: d["number"])  # the number stands for the star: one star has several
        paths = dict(zip(passed["number"], passed["paths"]))
        scores = score_signals(passed, paths, {"tess": a.models}, a.workers)["tess"]["trees_cnn"]
    threshold = json.loads((a.results / "results.json").read_text())["arms"]["trees_cnn"]["threshold"]
    done["model_prob"] = scores
    done["accepted"] = done["model_prob"] >= threshold
    done.drop(columns="paths").to_csv(a.results / "injection.csv", index=False)
    report = {"planets": len(done), "stars": len(hosts), "failed_runs": int(done["error"].notna().sum()) if "error" in done else 0, "table": table(done)}
    (a.results / "injection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
