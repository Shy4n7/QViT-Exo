"""Known-answer test of the pixel check: planets should be on target, retired neighbour cases off it.

The check was adjusted once on the stars in pixel_check_development.csv, so
those are left out here.

python scripts/check_pixels_tess.py --per-class 150
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_tess_benchmark import FIRST_SECTOR_BTJD, SECTOR_DAYS, choose_tois
from tess_hunt.pixels import pixel_check

NEIGHBOUR_WORDS = r"\bNEB\b|centroid offset"


def nearest_sectors(folder: Path) -> dict[int, list[int]]:
    found: dict[int, list[int]] = {}
    for f in folder.glob("*_lc.fits"):
        tic, sector = re.search(r"_(\d+)-s(\d+)_", f.name).groups()
        found.setdefault(int(tic), []).append(int(sector))
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--koi-catalog", type=Path, default=Path("data/splits/koi_catalog_raw.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--out", type=Path, default=Path("results/tess"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    sectors = nearest_sectors(a.cache / "lightcurves")
    df = choose_tois(a.cache / "catalogs", a.koi_catalog, 10**6, seed=0)
    notes = pd.read_csv(a.cache / "catalogs" / "toi.csv", comment="#", low_memory=False).set_index("TOI")["Comments"].astype(str)
    neighbour = df["toi"].map(notes).str.contains(NEIGHBOUR_WORDS, case=False, regex=True)
    used = pd.read_csv(a.out / "pixel_check_development.csv")["tic"]
    df = df[df["tic"].isin(sectors) & ~df["tic"].isin(used)]
    picked = pd.concat([df[df["label"] == 1].head(a.per_class).assign(truth="planet"),
                        df[(df["label"] == 0) & neighbour].head(a.per_class).assign(truth="neighbour")])

    def run(r):
        sector = min(sectors[r["tic"]], key=lambda s: abs(FIRST_SECTOR_BTJD + SECTOR_DAYS * (s - 0.5) - r["epoch"]))
        return {**r, "sector": sector, **pixel_check({**r, "sector": sector}, r["period"], r["epoch"], r["duration"])}

    with ThreadPoolExecutor(4) as pool:
        out = pd.DataFrame(pool.map(run, picked.to_dict("records")))
    out.to_csv(a.out / "pixel_check.csv", index=False)
    counts = pd.crosstab(out["truth"], out["verdict"]).to_dict("index")
    (a.out / "pixel_check.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
