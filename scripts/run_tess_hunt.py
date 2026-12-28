"""Search new TESS stars for transiting-planet candidates.

Example
-------
python scripts/run_tess_hunt.py --per-pool 30 --out results/tess_hunt
python scripts/run_tess_hunt.py --per-pool 30 --checkpoint models/quantum_vit/best_model.pt

If models/tess/weighed.joblib exists (scripts/train_weighed.py makes it), only a
few strict rules reject signals and that model decides about the rest. With only
the models of scripts/train_tess.py, every check is strict and signals that pass the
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Lock
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from tess_hunt.binaries import add_lists
from tess_hunt.catalogs import KnownObjects
from tess_hunt.folded import save_folded
from tess_hunt.gpu_bls import use_gpu
from tess_hunt.mast_fast import candidate_stars, choose, download, products, spoc_sectors, stars_from_lists, with_more_sectors
from tess_hunt.neighbours import add_neighbour_check
from tess_hunt.repeat import add_repeat_check
from tess_hunt.pixels import pixel_check_with_images
from tess_hunt.report import plot_signal, write_summary
from tess_hunt.score import baseline_score
from tess_hunt.sectors import search_star
from tess_hunt.steady import steady_check, steady_checks
from tess_hunt.targets import POOLS
from tess_hunt.weighed import load, passes_strict

RECENT_SECTORS = 7
MODELS_KNOW_SECTORS = 4  # the models learned from at most this many sectors per star
BATCH = 50

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tess_hunt")


def apply_models(df: pd.DataFrame, scores: pd.DataFrame, arm: str, threshold: float) -> pd.DataFrame:
    """Add the model's answer; a signal without a score keeps its verdict."""
    prob = scores[arm].reindex(df.index).astype(float)
    return df.assign(model_prob=prob, passed=df["passed"] & ~(prob < threshold))


def add_images(scores: pd.DataFrame, arm: str, threshold: float, images: dict, models_dir: Path, results: Path) -> tuple[pd.DataFrame, float]:
    """Improve the scores with the image model, if it was trained (scripts/train_pixel_vit.py)."""
    from tess_hunt.image_model import ImageModel

    if scores.empty or not results.exists() or not any(models_dir.glob("pixel_*.pt")):
        return scores, threshold
    model = ImageModel(models_dir, results)
    return scores.assign(**{arm: model.combine(scores[arm], [images.get(i) for i in scores.index])}), model.threshold


def score_with_models(df: pd.DataFrame, paths: dict, images: dict, models_dir: Path, results: Path) -> pd.DataFrame:
    from run_tess_benchmark import score_signals

    report = json.loads(results.read_text())
    arm = report["recommended"]
    todo = df[df["passed"] & df["tic"].isin(paths)]
    if todo.empty:
        return df.assign(model_prob=np.nan)
    signals = pd.DataFrame({"tic": todo["tic"], "rank": todo.groupby("tic").cumcount(), "period": todo["period"],
                            "epoch": todo["t0"], "duration": todo["dur_h"] / 24, "radius": todo["star_radius"], "teff": todo["star_teff"]})
    scores = score_signals(signals, paths, {"tess": models_dir}, workers=4)["tess"]
    scores, threshold = add_images(scores, arm, report["arms"][arm]["threshold"], images, models_dir, results.with_name("pixel_vit.json"))
    out = apply_models(df, scores, arm, threshold)
    log.info("%s: %d signals scored, %d dropped", arm, len(scores), int(df["passed"].sum() - out["passed"].sum()))
    return out


def search_all(stars, files, author, known, qvit, workers, gpu=False):
    """Search the stars in parallel; yields (star, known objects nearby, results)."""
    tics = list(files)
    with ProcessPoolExecutor(workers, initializer=use_gpu if gpu else None, initargs=(Lock(),) if gpu else ()) as pool:
        for start in range(0, len(tics), BATCH):  # results hold whole light curves, so few may wait in memory
            batch = tics[start:start + BATCH]
            near = {tic: known.nearby(stars[tic]["ra"], stars[tic]["dec"]) for tic in batch}
            jobs = {pool.submit(search_star, stars[tic], files[tic], author, near[tic], qvit): tic for tic in batch}
            for job in as_completed(jobs):
                tic = jobs[job]
                try:
                    star, _, res = job.result()
                except Exception as e:
                    log.warning("search failed TIC %s: %s", tic, e)
                    continue
                yield star, near[tic], res
            log.info("%d of %d stars searched", start + len(batch), len(tics))


def judge(df: pd.DataFrame, paths: dict, images: dict, model) -> pd.DataFrame:
    """The weighed model decides about every signal that passes the strict rules; one it cannot score keeps its verdict."""
    todo = df[df["failed"].map(passes_strict)].assign(rank=df.groupby("tic").cumcount(), epoch=df["t0"], duration=df["dur_h"] / 24,
                                                      radius=df["star_radius"], teff=df["star_teff"])
    prob = model.score_signals(todo, paths, images, workers=4).reindex(df.index).astype(float)
    log.info("weighed model: %d signals scored, %d accepted", prob.notna().sum(), (prob >= model.limit).sum())
    return df.assign(model_prob=prob, passed=np.where(prob.notna(), prob >= model.limit, df["passed"]).astype(bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=list(POOLS))
    ap.add_argument("--per-pool", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/tess_hunt")
    ap.add_argument("--skip", nargs="+", default=[], help="stars_searched.csv files of earlier hunts: do not search these stars again")
    ap.add_argument("--catalog-dir", default="data/catalogs")
    ap.add_argument("--fits-cache", default="data/tess_fits")
    ap.add_argument("--checkpoint", default=None, help="QViT-Exo weights (optional)")
    ap.add_argument("--model-type", default="quantum", choices=["quantum", "classical"])
    ap.add_argument("--max-sectors", type=int, default=4, help="TESS-SPOC sectors searched together per star, except in the deep pool")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpu", action="store_true", help="search on the GPU; more workers load it more, and each needs 1 GB of memory")
    ap.add_argument("--tess-models", type=Path, default=Path("models/tess"))
    ap.add_argument("--tess-results", type=Path, default=Path("results/tess/results.json"))
    a = ap.parse_args()

    out = Path(a.out); (out / "plots").mkdir(parents=True, exist_ok=True)
    known = KnownObjects(a.catalog_dir, a.skip)
    model = load(a.tess_models, a.tess_results.with_name("pixel_vit.json"))
    qvit = None
    if a.checkpoint:
        from tess_hunt.score import QViTScorer
        qvit = QViTScorer(a.checkpoint, a.model_type)
    rng = np.random.default_rng(a.seed)

    rows, n_by_pool, searched, pool_info, paths, images = [], {}, [], {}, {}, {}
    for pool in a.pools:
        author = POOLS[pool]["author"]
        if author == "TESS-SPOC":
            sectors = POOLS[pool]["sectors"] or spoc_sectors()[-RECENT_SECTORS:]
            picked, info = stars_from_lists(pool, sectors, a.per_pool, known, rng), f"sectors {sectors[0]}-{sectors[-1]}"
        else:
            nearby = candidate_stars(pool, known, rng, want=max(120, 2 * a.per_pool))
            picked, info = choose(nearby, products(nearby, author), a.per_pool, rng), "any sector"
        pool_info[pool] = info
        log.info("%s: %d stars without a TOI/CTOI/planet picked (%s)", pool, len(picked), info)
        n_by_pool[pool] = 0
        stars, files = {s["tic"]: s for s in picked}, {}
        n_sectors = POOLS[pool].get("n_sectors", a.max_sectors)
        multi = author == "TESS-SPOC" and n_sectors > 1
        rows_of_picked = products(stars, author) if multi and picked else []
        for entry, path in download(with_more_sectors(picked, rows_of_picked, n_sectors if multi else 1), a.fits_cache):
            files.setdefault(entry["tic"], {})[entry["file_sector"]] = str(path)
        if author == "TESS-SPOC":
            paths.update({tic: list(f.values()) for tic, f in files.items()})
        for star, near, res in search_all(stars, files, author, known, qvit, a.workers, a.gpu):
            n_by_pool[pool] += 1
            searched.append({**{k: v for k, v in star.items() if k != "url"}, "sectors": ";".join(map(str, sorted(files[star["tic"]])))})
            for row, sig, (t, f, flat, pgram, checks) in res:
                row = {**row, "n_known_within_2arcmin": len(near), "star_radius": star["radius"], "star_teff": star["teff"], "ra": star["ra"], "dec": star["dec"]}
                star = {**star, **{k: row[k] for k in ("sector", "camera", "ccd")}}
                weigh = model is not None and author == "TESS-SPOC" and passes_strict(row["failed"])
                if (row["passed"] or weigh) and len(files[star["tic"]]) > MODELS_KNOW_SECTORS:
                    dips = steady_checks(steady_check(t, f, sig.period, sig.t0, sig.duration))
                    checks, steady = {**checks, **dips}, all(ok for ok, *_ in dips.values())
                    row = {**row, "passed": row["passed"] and steady, "failed": ";".join(k for k, v in checks.items() if not v[0]),
                           **{f"chk_{k}": v[1] for k, v in dips.items()}}
                    weigh = weigh and steady
                if row["passed"] or weigh:
                    pixel, images[len(rows)] = pixel_check_with_images(star, sig.period, sig.t0, sig.duration)
                    on_target, off_target = pixel["verdict"] == "on_target", pixel["verdict"] == "off_target"
                    checks = {**checks, "dip_on_target": (on_target, f"{pixel['verdict']} {pixel['offset']} px",
                                                          "hard" if off_target else "soft")}
                    row = {**row, "passed": row["passed"] and not off_target, "score": baseline_score(sig, checks),
                           "failed": ";".join(k for k, v in checks.items() if not v[0]),
                           "chk_dip_on_target": checks["dip_on_target"][1]}
                rows.append(row)
                if row["passed"] or weigh:
                    save_folded(out / "folded", star, files[star["tic"]][star["sector"]], sig, t, flat)
                if row["passed"] or weigh or row["snr"] >= 10:
                    plot_signal(out / "plots" / f"TIC{star['tic']}_s{star['sector']}_P{sig.period:.3f}.png",
                                star, sig, t, f, flat, pgram, checks)

    df = pd.DataFrame(rows)
    df.to_csv(out / "all_signals.csv", index=False)  # kept even if the models fail
    if len(df) and model:
        df = judge(df, paths, images, model)
    elif len(df) and a.tess_models.exists():
        df = score_with_models(df, paths, images, a.tess_models, a.tess_results)
    df.to_csv(out / "all_signals.csv", index=False)
    pd.DataFrame(searched).to_csv(out / "stars_searched.csv", index=False)
    cands = df[df["passed"]].sort_values("score", ascending=False) if len(df) else df
    if len(cands):
        cands = add_lists(add_repeat_check(add_neighbour_check(cands), a.fits_cache))
    cands.to_csv(out / "candidates.csv", index=False)
    write_summary(out, rows, n_by_pool, cands.to_dict("records"))
    print(json.dumps({"stars": n_by_pool, "pool_sectors": pool_info, "signals": len(df),
                      "candidates": len(cands)}))


if __name__ == "__main__":
    main()
