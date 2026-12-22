"""Train the vetting models on TESS and test them on the stars of the known-answer test.

The test stars are the ones scripts/run_tess_benchmark.py scored with the
Kepler models, so the two sets of numbers compare directly. Every other
labelled TOI is used for train, val and calibration. No star, and no neighbour
within 2 arcmin of another star (they can share one eclipsing binary), is in
two splits.

Two ways of training, chosen between on val only:
    tess_only     from scratch (the ViT from ImageNet) on TESS
    kepler_start  networks continue from the Kepler weights, trees see both sets

python scripts/train_tess.py --download-only
python scripts/train_tess.py
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from astropy import units as u
from astropy.coordinates import SkyCoord
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_comparison import SIMPLEST_FIRST, TIE_MARGIN, evaluate, load_split, predict, train
from run_tess_benchmark import ARMS, choose_tois, fetch, load_inputs
from src.data.dataset import SCALING_FILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train_tess")

MODES = ("tess_only", "kepler_start")
NEIGHBOUR_ARCSEC = 120
SHARES = {"train": 0.70, "val": 0.15, "cal": 0.15}


def assign_splits(df: pd.DataFrame, test_per_class: int, seed: int) -> pd.DataFrame:
    """First test_per_class stars of each label are test; the rest are split at random.

    A star with a neighbour in the list is dropped unless it is a test star.
    """
    test = df.groupby("label").cumcount() < test_per_class
    sky = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
    first, second, _, _ = sky.search_around_sky(sky, NEIGHBOUR_ARCSEC * u.arcsec)
    crowded = np.zeros(len(df), bool)
    crowded[first[first != second]] = True
    order = np.random.default_rng(seed).random(len(df))
    split = np.select([order < SHARES["train"], order < SHARES["train"] + SHARES["val"]], ["train", "val"], "cal")
    return df.assign(split=np.where(test, "test", split))[test | ~crowded].reset_index(drop=True)


def split_inputs(rows: pd.DataFrame, inputs: dict, scaling) -> dict[str, dict]:
    features = ((inputs["features"] - scaling["mean"]) / scaling["std"]).astype(np.float32)
    out = {}
    for name in ("train", "val", "cal", "test"):
        i = np.flatnonzero(rows["split"] == name)
        out[name] = {"y": rows["label"].to_numpy(int)[i], "star": rows["tic"].to_numpy()[i],
                     "image": inputs["image"][i], "views": inputs["views"][i], "features": features[i]}
    return out


def fit_and_score(arm, mode, seed, sets, kepler, kepler_models, checkpoint_stem) -> dict[str, np.ndarray]:
    if arm == "boosted_trees":
        parts = [sets["train"]] + ([kepler] if mode == "kepler_start" else [])
        trees = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=seed)
        trees.fit(np.concatenate([p["features"] for p in parts]), np.concatenate([p["y"] for p in parts]))
        joblib.dump(trees, checkpoint_stem.with_suffix(".joblib"))
        return {n: trees.predict_proba(sets[n]["features"])[:, 1] for n in ("val", "cal", "test")}
    start = kepler_models / f"{arm}_seed{seed}.pt" if mode == "kepler_start" else None
    model = train(arm, seed, sets["train"], sets["val"], checkpoint_stem.with_suffix(".pt"), start)
    scores = {n: predict(model, sets[n], arm) for n in ("val", "cal", "test")}
    del model
    torch.cuda.empty_cache()
    return scores


def interval(y, a, b=None, metric=roc_auc_score) -> list[float]:
    """95% interval of metric(a), or of metric(a) - metric(b). One signal per star, so stars are resampled."""
    rng, out = np.random.default_rng(0), []
    for _ in range(2000):
        i = rng.integers(len(y), size=len(y))
        out.append(metric(y[i], a[i]) - (metric(y[i], b[i]) if b is not None else 0))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-per-class", type=int, default=300, help="--per-class of run_tess_benchmark.py")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("results/tess"))
    ap.add_argument("--models-dir", type=Path, default=Path("models/tess"))
    ap.add_argument("--kepler-models", type=Path, default=Path("models/viability"))
    ap.add_argument("--koi-catalog", type=Path, default=Path("data/splits/koi_catalog_raw.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--download-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.models_dir.mkdir(parents=True, exist_ok=True)

    df = assign_splits(choose_tois(a.cache / "catalogs", a.koi_catalog, 10**6, seed=0), a.test_per_class, seed=0)
    paths = fetch(df, a.cache / "lightcurves")
    if a.download_only:
        return
    rows, inputs = load_inputs(df, paths, a.workers)
    rows.to_csv(a.out / "signals.csv", index=False)
    scaling = np.load(a.kepler_models / SCALING_FILE)
    shutil.copy(a.kepler_models / SCALING_FILE, a.models_dir / SCALING_FILE)
    sets = split_inputs(rows, inputs, scaling)
    log.info("signals (planets): %s", {n: (len(s["y"]), int(s["y"].sum())) for n, s in sets.items()})
    kepler = load_split(Path("data/splits/train.csv"), Path("data/processed"))
    kepler = {**kepler, "features": ((kepler["features"] - scaling["mean"]) / scaling["std"]).astype(np.float32)}

    val, cal, test = sets["val"], sets["cal"], sets["test"]
    scores: dict[str, dict[str, dict]] = {}
    for mode in MODES:
        for arm in ARMS:
            runs = []
            for seed in a.seeds:
                saved = a.out / f"{arm}_{mode}_seed{seed}.npz"
                if not saved.exists():
                    np.savez(saved, **fit_and_score(arm, mode, seed, sets, kepler, a.kepler_models,
                                                    a.models_dir / f"{arm}_{mode}_seed{seed}"))
                runs.append(dict(np.load(saved)))
            scores.setdefault(arm, {})[mode] = {n: np.mean([r[n] for r in runs], axis=0) for n in ("val", "cal", "test")}
    scores["trees_cnn"] = {m: {n: (scores["boosted_trees"][m][n] + scores["cnn"][m][n]) / 2 for n in ("val", "cal", "test")}
                           for m in MODES}

    val_pr = {arm: {m: average_precision_score(val["y"], s["val"]) for m, s in by_mode.items()} for arm, by_mode in scores.items()}
    mode_of = {arm: max(MODES, key=v.get) for arm, v in val_pr.items()}
    best = {arm: scores[arm][m] for arm, m in mode_of.items()}
    for arm in ARMS:
        for saved in a.models_dir.glob(f"{arm}_{mode_of[arm]}_seed*"):
            shutil.copy(saved, saved.with_name(saved.name.replace(f"_{mode_of[arm]}", "")))
    top = max(val_pr[arm][m] for arm, m in mode_of.items())
    recommended = next(arm for arm in SIMPLEST_FIRST if val_pr[arm][mode_of[arm]] >= top - TIE_MARGIN)

    before = pd.read_csv("results/viability/tess_predictions.csv").set_index("tic").reindex(test["star"])
    seen = before["label"].notna().to_numpy()
    results = {"splits": {n: {"n": len(s["y"]), "planets": int(s["y"].sum())} for n, s in sets.items()},
               "val_pr_auc": val_pr, "chosen_mode": mode_of, "recommended": recommended, "arms": {}, "differences": {}}
    for arm, s in best.items():
        old = before[f"{arm}_as_trained"].to_numpy()
        results["arms"][arm] = {
            **evaluate(val, cal, test, s["val"], s["cal"], s["test"]), "roc_auc_95ci": interval(test["y"], s["test"]),
            "test_roc_auc_by_mode": {m: roc_auc_score(test["y"], scores[arm][m]["test"]) for m in MODES},
            "gain_over_kepler_model": roc_auc_score(test["y"][seen], s["test"][seen]) - roc_auc_score(test["y"][seen], old[seen]),
            "gain_95ci": interval(test["y"][seen], s["test"][seen], old[seen])}
    for x, y in (("vit_quantum", "vit_control"), ("vit_classical", "boosted_trees"), ("cnn", "boosted_trees"), ("vit_classical", "trees_cnn")):
        results["differences"][f"{x} - {y}"] = {
            "roc_auc": roc_auc_score(test["y"], best[x]["test"]) - roc_auc_score(test["y"], best[y]["test"]),
            "95ci": interval(test["y"], best[x]["test"], best[y]["test"])}
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"tic": test["star"], "is_planet": test["y"], **{k: v["test"] for k, v in best.items()}}
                 ).to_csv(a.out / "test_predictions.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
