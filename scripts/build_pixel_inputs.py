"""Download TESS pixels for every signal of scripts/train_tess.py and keep the images around its dip.

One sector per star: the earliest one with at least two transits, because later
sectors have faster cadence and files up to ten times larger. Resumable.

python scripts/build_pixel_inputs.py
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from check_pixels_tess import nearest_sectors
from run_tess_benchmark import FIRST_SECTOR_BTJD, SECTOR_DAYS
from tess_hunt.mast_fast import read_lc
from tess_hunt.pixels import difference_images, locate, star_pixels

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("pixel_inputs")


def expected_transits(sector: int, signal: dict) -> int:
    start = FIRST_SECTOR_BTJD + SECTOR_DAYS * (sector - 1)
    first = np.ceil((start - signal["epoch"]) / signal["period"])
    return int(max(np.floor((start + SECTOR_DAYS - signal["epoch"]) / signal["period"]) - first + 1, 0))


def pick_sector(sectors: list[int], signal: dict) -> int:
    enough = [s for s in sectors if expected_transits(s, signal) >= 2]
    return min(enough) if enough else max(sorted(sectors), key=lambda s: expected_transits(s, signal))


def build(signal: dict, sectors: list[int], cache: Path) -> str:
    path = cache / "pixels" / f"{signal['tic']}.npz"
    if path.exists():
        return "saved"
    sector = pick_sector(sectors, signal)
    try:
        light_curve = next((cache / "lightcurves").glob(f"*_{signal['tic']:016d}-s{sector:04d}_*"))
        header = read_lc(light_curve, "TESS-SPOC")[4]
        time, cube, target = star_pixels({**signal, **header, "sector": sector})
    except Exception as e:
        log.warning("TIC %s sector %d: %s", signal["tic"], sector, e)
        return "download failed"
    ephemeris = signal["period"], signal["epoch"], signal["duration"]
    images = difference_images(time, cube, *ephemeris)
    if images is None:
        np.savez(path, usable=False, sector=sector)
        return "no usable pixels"
    image, noise, _, average = images
    found = locate(time, cube, target, *ephemeris)
    np.savez(path, usable=True, sector=sector, difference=image, noise=noise, average=average, target=target,
             verdict=found["verdict"], detection=found["detection"], offset=found["offset"])
    return "built"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", type=Path, default=Path("results/tess/signals.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    (a.cache / "pixels").mkdir(parents=True, exist_ok=True)
    sectors = nearest_sectors(a.cache / "lightcurves")
    signals = [s for s in pd.read_csv(a.signals).to_dict("records") if s["tic"] in sectors]
    signals.sort(key=lambda s: pick_sector(sectors[s["tic"]], s))  # stars of the same file together, small files first
    with ThreadPoolExecutor(a.workers) as pool:
        done = []
        for state in pool.map(lambda s: build(s, sectors[s["tic"]], a.cache), signals):
            done.append(state)
            if len(done) % 100 == 0:
                log.info("%d of %d: %s", len(done), len(signals), pd.Series(done).value_counts().to_dict())
    print(pd.Series(done).value_counts().to_dict())


if __name__ == "__main__":
    main()
