"""Does searching more than four sectors find smaller planets?

Takes bright, quiet stars without known planets from a finished hunt, hides
small artificial planets in them, and searches the same light curves with
different numbers of sectors. Each star is also searched without a planet, to
count false alarms.

python scripts/more_sectors_test_tess.py <hunt folder>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time as clock
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from blind_recovery_tess import MIN_SNR, matches
from tess_hunt.inject import RSUN_PER_REARTH, orbit_in_stellar_radii, write_with_planet
from tess_hunt.mast_fast import download, products, read_lc, with_more_sectors
from tess_hunt.sectors import search_star

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("more_sectors")

RADII, PERIODS = (0.8, 4.0), (1.0, 25.0)  # Earth radii and days, both log-uniform
RADIUS_BINS = (0.8, 1.25, 1.75, 2.5, 4.0)
MAX_IMPACT, MAX_TMAG, STAR_RADIUS = 0.9, 11.5, (0.3, 1.5)


def search(star: dict, paths: list, planet: dict | None) -> dict:
    start = clock.time()
    _, _, results = search_star(star, dict(enumerate(paths)))
    out = {"seconds": clock.time() - start, "passing_signals": sum(bool(r["passed"]) for r, *_ in results)}
    if planet is None:
        return out
    duration = planet["period"] / np.pi * np.arcsin(min(1.0, np.sqrt(1 - planet["impact"] ** 2) / planet["orbit"]))
    truth = {"period": planet["period"], "epoch": planet["t0"], "duration": duration}
    hits = [r for r, s, _ in results if s.snr >= MIN_SNR and matches({"period": s.period, "epoch": s.t0, "duration": s.duration}, truth) != "none"]
    return {**out, "found": bool(hits), "passed_checks": any(bool(r["passed"]) for r in hits), "failed": hits[0]["failed"] if hits else None}


def run(job) -> list[dict]:
    number, star, files, counts, hide = job
    rng = np.random.default_rng(number)
    out = {"number": number, "tic": star["tic"], "tmag": star["tmag"]}
    known = {k: star[k] for k in ("tic", "radius", "mass", "teff")}
    try:
        if not hide:
            return [{**out, "sectors": n, **search(known, files[:n], None)} for n in counts]
        radius, period = (float(np.exp(rng.uniform(*np.log(limits)))) for limits in (RADII, PERIODS))
        planet = {"period": period, "t0": float(np.nanmin(read_lc(files[0], "TESS-SPOC")[0]) + rng.uniform(0, period)),
                  "planet_ratio": radius * RSUN_PER_REARTH / star["radius"], "orbit": orbit_in_stellar_radii(period, star["radius"]),
                  "impact": float(rng.uniform(0, MAX_IMPACT))}
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.fits" for i in range(len(files))]
            for source, target in zip(files, paths):
                write_with_planet(source, target, None, planet)
            return [{**out, "radius_earth": radius, "period": period, "sectors": n, **search(known, paths[:n], planet)} for n in counts]
    except Exception as e:
        log.warning("TIC %s: %s", star["tic"], e)
        return [{**out, "sectors": n, "error": str(e)[:120]} for n in counts]


def pick_stars(hunt: Path, n: int, sectors: int, cache: str) -> list[tuple[dict, list]]:
    stars = pd.read_csv(hunt / "stars_searched.csv")
    stars = stars[(stars["tmag"] < MAX_TMAG) & stars["radius"].between(*STAR_RADIUS)]
    rows = products(dict.fromkeys(stars["tic"]), "TESS-SPOC")
    many = pd.DataFrame(rows, columns=["tic", "sector", "url"]).query("sector <= 200").groupby("tic")["sector"].nunique()
    stars = stars[stars["tic"].map(many) >= sectors].sample(frac=1, random_state=0).head(n)
    urls = {(t, s): u for t, s, u in rows}
    picked = [{**star, "url": urls[star["tic"], star["sector"]]} for star in stars.to_dict("records")]
    files = {}
    for entry, path in download(with_more_sectors(picked, rows, sectors), cache):
        files.setdefault(entry["tic"], []).append(path)
    return [(star, files[star["tic"]]) for star in picked if len(files.get(star["tic"], [])) == sectors]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hunt", type=Path, help="output folder of run_tess_hunt.py")
    ap.add_argument("--stars", type=int, default=50)
    ap.add_argument("--per-star", type=int, default=4)
    ap.add_argument("--sectors", type=int, nargs="+", default=[4, 12, 24])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fits-cache", default="data/tess_fits")
    ap.add_argument("--out", type=Path, default=Path("results/tess"))
    a = ap.parse_args()

    stars = pick_stars(a.hunt, a.stars, max(a.sectors), a.fits_cache)
    jobs = [(100 * i + j, star, files, a.sectors, j > 0) for i, (star, files) in enumerate(stars) for j in range(a.per_star + 1)]
    log.info("%d stars, %d searches each with %s sectors", len(stars), len(jobs), a.sectors)
    done = []
    with ProcessPoolExecutor(a.workers) as pool:
        for rows in pool.map(run, jobs):
            done += rows
            if len(done) % (20 * len(a.sectors)) == 0:
                log.info("%d of %d", len(done) // len(a.sectors), len(jobs))
    done = pd.DataFrame(done)
    done.to_csv(a.out / "more_sectors.csv", index=False)
    hidden = done.dropna(subset=["found"])
    size = pd.cut(hidden["radius_earth"], RADIUS_BINS).astype(str)
    empty = done[done["radius_earth"].isna()]
    report = {"stars": len(stars), "by_size": hidden.assign(size=size).groupby(["size", "sectors"]).agg(
                  planets=("found", "size"), found=("found", "sum"), passed_checks=("passed_checks", "sum")).astype(int).reset_index().to_dict("records"),
              "without_planet": empty.groupby("sectors").agg(stars=("tic", "size"), passing_signals=("passing_signals", "sum")).astype(int).reset_index().to_dict("records"),
              "median_seconds": done.groupby("sectors")["seconds"].median().round(1).to_dict()}
    (a.out / "more_sectors.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
