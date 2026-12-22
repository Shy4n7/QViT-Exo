"""Search new TESS stars for transiting-planet candidates.

Example
-------
python scripts/run_tess_hunt.py --per-pool 30 --out results/tess_hunt
python scripts/run_tess_hunt.py --per-pool 30 --checkpoint models/quantum_vit/best_model.pt

If models/tess exists (scripts/train_tess.py makes it), signals that pass the
checks are also scored by the TESS-trained models and dropped when the
recommended model says no. TGLC light curves are not scored: the models never
saw any.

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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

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


def apply_models(df: pd.DataFrame, scores: pd.DataFrame, arm: str, threshold: float) -> pd.DataFrame:
    """Add the model's answer; a signal without a score keeps its verdict."""
    prob = scores[arm].reindex(df.index).astype(float)
    return df.assign(model_prob=prob, passed=df["passed"] & ~(prob < threshold))


def score_with_models(df: pd.DataFrame, paths: dict, models_dir: Path, results: Path) -> pd.DataFrame:
    from run_tess_benchmark import score_signals

    report = json.loads(results.read_text())
    arm = report["recommended"]
    todo = df[df["passed"] & df["tic"].isin(paths)]
    if todo.empty:
        return df.assign(model_prob=np.nan)
    signals = pd.DataFrame({"tic": todo["tic"], "rank": todo.groupby("tic").cumcount(), "period": todo["period"],
                            "epoch": todo["t0"], "duration": todo["dur_h"] / 24, "radius": todo["star_radius"], "teff": todo["star_teff"]})
    scores = score_signals(signals, paths, {"tess": models_dir}, workers=4)["tess"]
    out = apply_models(df, scores, arm, report["arms"][arm]["threshold"])
    log.info("%s: %d signals scored, %d dropped", arm, len(scores), int(df["passed"].sum() - out["passed"].sum()))
    return out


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
    ap.add_argument("--tess-models", type=Path, default=Path("models/tess"))
    ap.add_argument("--tess-results", type=Path, default=Path("results/tess/results.json"))
    a = ap.parse_args()

    out = Path(a.out); (out / "plots").mkdir(parents=True, exist_ok=True)
    known = KnownObjects(a.catalog_dir)
    qvit = None
    if a.checkpoint:
        from tess_hunt.score import QViTScorer
        qvit = QViTScorer(a.checkpoint, a.model_type)
    rng = np.random.default_rng(a.seed)

    rows, n_by_pool, searched, pool_info, paths = [], {}, [], {}, {}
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
            star = {**star, "radius": star.get("radius") or hdr["radius"], "teff": star.get("teff") or hdr["teff"]}
            if author == "TESS-SPOC":
                paths[star["tic"]] = [str(path)]
            near = known.nearby(star["ra"], star["dec"])
            try:
                res = process(star, time, flux, q, cen, near, qvit)
            except Exception as e:
                log.warning("process failed TIC %s: %s", star["tic"], e)
                continue
            n_by_pool[pool] += 1
            searched.append({k: v for k, v in star.items() if k != "url"})
            for row, sig, (t, f, flat, pgram, checks) in res:
                row = {**row, "n_known_within_2arcmin": len(near), "star_radius": star["radius"], "star_teff": star["teff"]}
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
    df.to_csv(out / "all_signals.csv", index=False)  # kept even if the models fail
    if len(df) and a.tess_models.exists():
        df = score_with_models(df, paths, a.tess_models, a.tess_results)
    df.to_csv(out / "all_signals.csv", index=False)
    pd.DataFrame(searched).to_csv(out / "stars_searched.csv", index=False)
    cands = df[df["passed"]].sort_values("score", ascending=False) if len(df) else df
    cands.to_csv(out / "candidates.csv", index=False)
    write_summary(out, rows, n_by_pool, cands.to_dict("records"))
    print(json.dumps({"stars": n_by_pool, "pool_sectors": pool_info, "signals": len(df),
                      "candidates": len(cands)}))


if __name__ == "__main__":
    main()
