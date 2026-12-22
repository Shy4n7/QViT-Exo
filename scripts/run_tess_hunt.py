"""Search new TESS stars for transiting-planet candidates.

Example
-------
python scripts/run_tess_hunt.py --per-pool 30 --out results/tess_hunt
python scripts/run_tess_hunt.py --per-pool 30 --checkpoint models/quantum_vit/best_model.pt

Needs network access to *.stsci.edu (MAST) and *.ipac.caltech.edu (ExoFOP,
NASA Exoplanet Archive).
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
from tess_hunt.mast_fast import (candidate_stars, choose, download, products, read_lc,
                                 stars_from_sector)
from tess_hunt.pipeline import process
from tess_hunt.pixels import pixel_check
from tess_hunt.report import plot_signal, write_summary
from tess_hunt.score import baseline_score
from tess_hunt.targets import POOLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tess_hunt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=list(POOLS))
    ap.add_argument("--per-pool", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/tess_hunt")
    ap.add_argument("--catalog-dir", default="data/catalogs")
    ap.add_argument("--fits-cache", default="data/tess_fits")
    ap.add_argument("--recent-sector", type=int, default=None,
                    help="newest TESS-SPOC sector at MAST; recent pool is drawn straight from it")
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

    rows, n_by_pool, searched, pool_info = [], {}, [], {}
    for pool in a.pools:
        author = POOLS[pool]["author"]
        if pool == "recent" and a.recent_sector:
            picked = stars_from_sector(a.recent_sector, pool, a.per_pool, known, rng, author)
            info, cands = f"sector {a.recent_sector}", picked
        else:
            cands = candidate_stars(pool, known, rng, want=max(120, 6 * a.per_pool))
            picked, info = choose(pool, cands, products(cands, author), a.per_pool, rng)
        pool_info[pool] = info
        log.info("%s: %d stars without a TOI/CTOI/planet, %d picked (%s)", pool, len(cands), len(picked), info)
        n_by_pool[pool] = 0
        for star, path in download(picked, a.fits_cache):
            try:
                time, flux, q, cen, hdr = read_lc(path, author)
            except Exception as e:
                log.warning("read failed %s: %s", path, e)
                continue
            star["radius"] = star.get("radius") or hdr["radius"]
            near = known.nearby(star["ra"], star["dec"])
            try:
                res = process(star, time, flux, q, cen, near, qvit)
            except Exception as e:
                log.warning("process failed TIC %s: %s", star["tic"], e)
                continue
            n_by_pool[pool] += 1
            searched.append({k: v for k, v in star.items() if k != "url"})
            for row, sig, (t, f, flat, pgram, checks) in res:
                row["n_known_within_2arcmin"] = len(near)
                if row["passed"]:
                    pixel = pixel_check(star, sig.period, sig.t0, sig.duration)
                    on_target, off_target = pixel["verdict"] == "on_target", pixel["verdict"] == "off_target"
                    checks = {**checks, "dip_on_target": (on_target, f"{pixel['verdict']} {pixel['offset']} px",
                                                          "hard" if off_target else "soft")}
                    row = {**row, "passed": not off_target, "score": baseline_score(sig, checks),
                           "failed": ";".join(k for k, v in checks.items() if not v[0]),
                           "chk_dip_on_target": checks["dip_on_target"][1]}
                rows.append(row)
                if row["passed"] or row["snr"] >= 10:
                    plot_signal(out / "plots" / f"TIC{star['tic']}_s{star['sector']}_P{sig.period:.3f}.png",
                                star, sig, t, f, flat, pgram, checks)

    df = pd.DataFrame(rows)
    df.to_csv(out / "all_signals.csv", index=False)
    pd.DataFrame(searched).to_csv(out / "stars_searched.csv", index=False)
    cands = df[df["passed"]].sort_values("score", ascending=False) if len(df) else df
    cands.to_csv(out / "candidates.csv", index=False)
    write_summary(out, rows, n_by_pool, cands.to_dict("records"))
    print(json.dumps({"stars": n_by_pool, "pool_sectors": pool_info, "signals": len(df),
                      "candidates": len(cands)}))


if __name__ == "__main__":
    main()
