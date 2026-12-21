"""Search new TESS stars for transiting-planet candidates.

Example
-------
python scripts/run_tess_hunt.py --per-pool 30 --out results/tess_hunt
python scripts/run_tess_hunt.py --per-pool 30 --checkpoint models/quantum_vit/best_model.pt

Needs network access to mast.stsci.edu, exofop.ipac.caltech.edu and
exoplanetarchive.ipac.caltech.edu.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tess_hunt.catalogs import KnownObjects
from tess_hunt.pipeline import process
from tess_hunt.report import plot_signal, write_summary
from tess_hunt.targets import POOLS, draw_targets, lc_arrays

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tess_hunt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=list(POOLS))
    ap.add_argument("--per-pool", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/tess_hunt")
    ap.add_argument("--catalog-dir", default="data/catalogs")
    ap.add_argument("--recent-min-sector", type=int, default=None)
    ap.add_argument("--checkpoint", default=None, help="QViT-Exo weights (optional)")
    ap.add_argument("--model-type", default="quantum", choices=["quantum", "classical"])
    a = ap.parse_args()

    out = Path(a.out); (out / "plots").mkdir(parents=True, exist_ok=True)
    known = KnownObjects(a.catalog_dir)
    qvit = None
    if a.checkpoint:
        from tess_hunt.score import QViTScorer
        qvit = QViTScorer(a.checkpoint, a.model_type)
    rng = np.random.default_rng(a.seed)

    rows, n_by_pool, stars = [], {}, []
    for pool in a.pools:
        n_by_pool[pool] = 0
        for star, lc in draw_targets(pool, a.per_pool, known, rng, a.recent_min_sector):
            n_by_pool[pool] += 1
            stars.append(star)
            time, flux, _err, q, cen = lc_arrays(lc)
            near = known.nearby(star["ra"], star["dec"])
            for row, sig, (t, f, flat, pgram, checks) in process(star, time, flux, q, cen, near, qvit):
                rows.append(row)
                if row["passed"] or row["snr"] >= 10:
                    plot_signal(out / "plots" / f"TIC{star['tic']}_P{sig.period:.3f}.png",
                                star, sig, t, f, flat, pgram, checks)
            log.info("%s %d/%d TIC %s done", pool, n_by_pool[pool], a.per_pool, star["tic"])

    df = pd.DataFrame(rows)
    df.to_csv(out / "all_signals.csv", index=False)
    pd.DataFrame(stars).to_csv(out / "stars_searched.csv", index=False)
    cands = df[df["passed"]].sort_values("score", ascending=False) if len(df) else df
    cands.to_csv(out / "candidates.csv", index=False)
    write_summary(out, rows, n_by_pool, cands.to_dict("records"))
    print(json.dumps({"stars": n_by_pool, "signals": len(df), "candidates": len(cands)}))


if __name__ == "__main__":
    main()
