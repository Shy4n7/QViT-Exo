"""Known-answer test on TESS: do the Kepler-trained models transfer?

Confirmed planets (CP, KP) against known false positives (FP) from the ExoFOP
TOI list. Nothing is trained or tuned here: models, feature scaling and
thresholds all come from scripts/run_comparison.py. Stars in the Kepler
catalogue are left out.

python scripts/run_tess_benchmark.py --per-class 300
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from astropy import units as u
from astropy.coordinates import SkyCoord
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_comparison import DEVICE, build, predict
from src.data.dataset import SCALING_FILE
from src.data.views import FEATURE_NAMES, make_views
from tess_hunt.catalogs import KnownObjects
from tess_hunt.mast_fast import download, products, read_lc

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("tess_benchmark")

LABELS = {"CP": 1, "KP": 1, "FP": 0}
ARMS = ("boosted_trees", "cnn", "vit_classical", "vit_quantum", "vit_control")
MAX_SECTORS = 4
FIRST_SECTOR_BTJD, SECTOR_DAYS = 1325.0, 27.4
BTJD_OFFSET = 2457000.0
KEPLER_CADENCE = 0.0204  # days


def choose_tois(cache: Path, koi_csv: Path, per_class: int, seed: int) -> pd.DataFrame:
    KnownObjects(cache)
    toi = pd.read_csv(cache / "toi.csv", comment="#", low_memory=False)
    df = pd.DataFrame({
        "tic": pd.to_numeric(toi["TIC ID"], errors="coerce"), "toi": toi["TOI"],
        "label": toi["TFOPWG Disposition"].map(LABELS), "period": toi["Period (days)"],
        "epoch": toi["Epoch (BJD)"] - BTJD_OFFSET, "duration": toi["Duration (hours)"] / 24,
        "radius": toi["Stellar Radius (R_Sun)"], "teff": toi["Stellar Eff Temp (K)"]})
    sky = SkyCoord(toi["RA"].astype(str), toi["Dec"].astype(str), unit=(u.hourangle, u.deg))
    df = df.assign(ra=sky.ra.deg, dec=sky.dec.deg)
    koi = pd.read_csv(koi_csv)
    _, separation, _ = sky.match_to_catalog_sky(SkyCoord(koi["ra"].to_numpy() * u.deg, koi["dec"].to_numpy() * u.deg))
    usable = (df[["tic", "label", "period", "epoch", "duration"]].notna().all(axis=1) & (df["period"] > 0)
              & (df["duration"] > 0) & (separation.arcsec > 20))
    df = df[usable].sample(frac=1, random_state=seed).drop_duplicates("tic")
    return df.groupby("label").head(per_class).astype({"tic": int, "label": int}).reset_index(drop=True)


def fetch(df: pd.DataFrame, cache: Path) -> dict[int, list[str]]:
    """Up to MAX_SECTORS TESS-SPOC light curves per star, nearest in time to the TOI epoch."""
    epochs, found = df.set_index("tic")["epoch"], {}
    for tic, sector, url in products({int(t): 1 for t in df["tic"]}, "TESS-SPOC"):
        if url.endswith("_lc.fits") and sector <= 200:
            found.setdefault(tic, set()).add((abs(FIRST_SECTOR_BTJD + SECTOR_DAYS * (sector - 0.5) - epochs[tic]), url))
    wanted = [dict(tic=t, url=url) for t, v in found.items() for _, url in sorted(v)[:MAX_SECTORS]]
    log.info("%d of %d stars have light curves, %d files", len(found), len(df), len(wanted))
    paths: dict[int, list[str]] = {}
    for star, path in download(wanted, cache):
        paths.setdefault(star["tic"], []).append(str(path))
    return paths


def bin_like_kepler(time, *columns):
    slot = np.floor(time / KEPLER_CADENCE).astype(int)
    _, inverse = np.unique(slot, return_inverse=True)
    count = np.bincount(inverse)
    return [np.bincount(inverse, c) / count for c in (time, *columns)]


def build_inputs(job):
    row, paths = job
    parts = []
    for path in paths:
        try:
            time, flux, quality, centroid, _ = read_lc(path, "TESS-SPOC")
        except (KeyError, OSError):
            continue
        ok = np.isfinite(time) & np.isfinite(flux) & (quality == 0) & np.isfinite(centroid[0]) & np.isfinite(centroid[1])
        if ok.sum() > 100:
            parts.append(bin_like_kepler(time[ok], flux[ok] / np.median(flux[ok]), centroid[0][ok], centroid[1][ok]))
    if not parts:
        return None
    parts.sort(key=lambda p: p[0][0])
    time, flux, cx, cy = (np.concatenate(c) for c in zip(*parts))
    try:
        v = make_views(time, flux, row["period"], row["epoch"], row["duration"], cx, cy,
                       np.array([len(p[0]) for p in parts]), row["radius"], row["teff"])
    except ValueError:
        return None
    return row, v.image.astype(np.float16), v.views.astype(np.float16), v.features


def load_inputs(df: pd.DataFrame, paths: dict[int, list[str]], workers: int) -> tuple[pd.DataFrame, dict]:
    jobs = [(row, paths[row["tic"]]) for row in df.to_dict("records") if row["tic"] in paths]
    with ProcessPoolExecutor(workers) as pool:
        done = [r for r in pool.map(build_inputs, jobs, chunksize=4) if r is not None]
    if not done:
        raise ValueError("no signal could be built")
    rows, images, views, features = zip(*done)
    return pd.DataFrame(rows), {"image": np.stack(images), "views": np.stack(views), "features": np.stack(features)}


def score(split: dict, models_dir: Path, seeds: list[int]) -> dict[str, np.ndarray]:
    scaling = np.load(models_dir / SCALING_FILE)
    split = {**split, "features": ((split["features"] - scaling["mean"]) / scaling["std"]).astype(np.float32),
             "y": np.zeros(len(split["features"]))}
    out = {}
    for arm in ARMS:
        runs = []
        for seed in seeds:
            if arm == "boosted_trees":
                runs.append(joblib.load(models_dir / f"{arm}_seed{seed}.joblib").predict_proba(split["features"])[:, 1])
                continue
            model = build(arm).to(DEVICE)
            model.load_state_dict(torch.load(models_dir / f"{arm}_seed{seed}.pt", map_location=DEVICE, weights_only=True))
            runs.append(predict(model, split, arm))
        out[arm] = np.mean(runs, axis=0)
    out["trees_cnn"] = (out["boosted_trees"] + out["cnn"]) / 2
    return out


def score_signals(signals: pd.DataFrame, paths: dict[int, list[str]], model_dirs: dict[str, Path], workers: int) -> dict[str, pd.DataFrame]:
    """Planet probability of every hunt signal (columns tic, rank, period, epoch, duration, radius, teff), per model folder."""
    done = {name: [] for name in model_dirs}
    signals = signals.assign(row=signals.index)
    for _, group in signals.groupby("rank"):  # load_inputs takes one signal per star
        try:
            rows, inputs = load_inputs(group, paths, workers)
        except ValueError as e:
            log.warning("signals not scored: %s", e)
            continue
        for name, folder in model_dirs.items():
            done[name].append(pd.DataFrame(score(inputs, folder, [0, 1, 2]), index=rows["row"]))
    return {name: pd.concat(parts) if parts else pd.DataFrame(columns=[*ARMS, "trees_cnn"], dtype=float)
            for name, parts in done.items()}


def without_centroid(split: dict) -> dict:
    """TESS pixels are five times wider than Kepler's, so centroid values mean something else there."""
    features = split["features"].copy()
    features[:, FEATURE_NAMES.index("centroid_sigma")] = 0.0
    features[:, FEATURE_NAMES.index("centroid_shift")] = -6.0
    return {**split, "features": features}


def summary(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    rng, boot = np.random.default_rng(0), []
    for _ in range(2000):
        i = rng.integers(len(y), size=len(y))
        boot.append(roc_auc_score(y[i], p[i]))
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "roc_auc_95ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "recall": float((p[y == 1] >= threshold).mean()), "false_positive_rate": float((p[y == 0] >= threshold).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--results", type=Path, default=Path("results/viability"))
    ap.add_argument("--models-dir", type=Path, default=Path("models/viability"))
    ap.add_argument("--koi-catalog", type=Path, default=Path("data/splits/koi_catalog_raw.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    a = ap.parse_args()

    df = choose_tois(a.cache / "catalogs", a.koi_catalog, a.per_class, seed=0)
    rows, split = load_inputs(df, fetch(df, a.cache / "lightcurves"), a.workers)
    y = rows["label"].to_numpy()
    log.info("%d signals built, %d planets", len(y), y.sum())
    thresholds = {k: v["ensemble"]["threshold"] for k, v in json.loads((a.results / "results.json").read_text())["arms"].items()}

    results = {"n": len(y), "planets": int(y.sum())}
    for name, data in (("as_trained", split), ("centroid_neutral", without_centroid(split))):
        scores = score(data, a.models_dir, a.seeds)
        results[name] = {arm: summary(y, p, thresholds[arm]) for arm, p in scores.items()}
        rows = rows.assign(**{f"{arm}_{name}": p for arm, p in scores.items()})
    rows.to_csv(a.results / "tess_predictions.csv", index=False)
    (a.results / "tess_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
