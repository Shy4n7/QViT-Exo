"""How well does the repeat check of tess_hunt/repeat.py tell planets from noise?

Uses the signals of scripts/tune_checks_tess.py, from the validation and
calibration stars and never the test stars, and checks them in sectors that
were not searched.

python scripts/check_repeats_tess.py
"""
from __future__ import annotations

import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from check_pixels_tess import nearest_sectors
from tess_hunt.mast_fast import download, products, read_lc
from tess_hunt.repeat import repeat_check, unused_sectors

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
RESULTS, LIGHT_CURVES = Path("results/tess"), Path("data/tess_benchmark/lightcurves")
SEARCHED = 4


def check(job) -> dict:
    row, used, new = job
    try:
        used, new = ([read_lc(p, "TESS-SPOC")[:3] for p in paths] for paths in (used, new))
        return {**row, **repeat_check(used, new, row["period"], row["epoch"], row["duration"])}
    except Exception as e:
        logging.warning("TIC %s: %s", row["tic"], e)
        return row


def main() -> None:
    signals = pd.read_csv(RESULTS / "check_tuning.csv")
    different = (signals["odd_even_sigma"] >= 3) & (signals["odd_even_difference"] > 0.15)
    signals = signals[signals["accepted_later"] & (signals["sde"] >= 8) & ~different]
    sectors = nearest_sectors(LIGHT_CURVES)
    used = {t: set(sorted(sectors[t])[:SEARCHED]) for t in signals["tic"]}
    rows = products({t: None for t in used}, "TESS-SPOC")
    files = {t: [] for t in used}
    for star, path in download([{"tic": t, "url": u} for t in used for u in unused_sectors(rows, t, used[t]).values()], "data/tess_fits"):
        files[star["tic"]].append(path)
    old = {t: [next(LIGHT_CURVES.glob(f"*_{t:016d}-s{s:04d}_*")) for s in used[t]] for t in used}
    columns = ["tic", "label", "match", "period", "epoch", "duration", "snr", "sde"]
    jobs = [(row, old[row["tic"]], files[row["tic"]]) for row in signals[columns].to_dict("records") if files[row["tic"]]]
    with ProcessPoolExecutor(8) as pool:
        out = pd.DataFrame(pool.map(check, jobs))
    out.to_csv(RESULTS / "repeat_check.csv", index=False)
    print(f"{len(signals)} signals, {len(out)} with unused sectors")


if __name__ == "__main__":
    main()
