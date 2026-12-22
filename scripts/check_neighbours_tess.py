"""How often can a neighbouring star be ruled out as the cause of a dip?

A neighbour is ruled out if its light, blocked completely, would still give a
shallower dip than the catalogue depth. Uses the stars of scripts/train_tess.py.

python scripts/check_neighbours_tess.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tess_hunt.neighbours import deepest_neighbour_dip, fetch_neighbours


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", type=Path, default=Path("results/tess/signals.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--out", type=Path, default=Path("results/tess/neighbours.json"))
    a = ap.parse_args()

    signals, saved = pd.read_csv(a.signals), a.cache / "neighbours.csv"
    if not saved.exists():
        fetch_neighbours(signals).to_csv(saved, index=False)
    fields = dict(list(pd.read_csv(saved).groupby("target")))
    toi = pd.read_csv(a.cache / "catalogs" / "toi.csv", comment="#", low_memory=False).set_index("TOI")
    depth = signals["toi"].map(toi["Depth (ppm)"]) / 1e6
    known_neighbour = signals["toi"].map(toi["Comments"].astype(str)).str.contains(r"\bNEB\b|centroid offset", case=False, regex=True)
    kind = np.select([signals["label"] == 1, known_neighbour], ["planets", "known_neighbour_cases"], "other_false_positives")
    dip = pd.Series([deepest_neighbour_dip(t, fields[t]) if t in fields else np.nan for t in signals["tic"]])
    usable = dip.notna() & depth.notna()
    report = {}
    for split in ("train", "test"):
        report[split] = {}
        for name in ("planets", "known_neighbour_cases", "other_false_positives"):
            rows = usable & (signals["split"] == split) & (kind == name)
            report[split][name] = {"stars": int(rows.sum()), "neighbour_ruled_out": int((dip < depth)[rows].sum())}
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
