"""Train the hunt's judge (tess_hunt/weighed.py) and fix its limit, without touching the blind test stars.

1. Search every train, val and calibration star as a hunt would, so that the
   models also learn from the noise signals a search finds.
2. Download the camera images around the val and calibration signals.
3. Train on the train stars. Networks stop early on val and are judged on
   calibration, and the other way round. The limit is the strictest one that
   still finds --planets of the val and calibration planets.

Resumable. Needs scripts/train_tess.py and scripts/train_pixel_vit.py first.

python scripts/train_weighed.py --gpu --workers 2
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import Lock
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from blind_recovery_tess import MIN_SNR, matches, signal_row
from check_pixels_tess import nearest_sectors
from run_comparison import load_split
from src.models.multi_view_cnn import MultiViewCNN
from tess_hunt.catalogs import write_atomic
from tess_hunt.dip_views import build_signal
from tess_hunt.gpu_bls import use_gpu
from tess_hunt.image_model import DEVICE, ImageModel, combined_inputs
from tess_hunt.pixels import pixel_check_with_images
from tess_hunt.sectors import search_star
from tess_hunt.weighed import FILE, checks_input, network_input, network_score, passes_strict, trees_input, trees_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train_weighed")

SEEDS = (0, 1, 2)
BATCH = 64
CHECKS = ("snr>=7.1", "sde>=8", "n_transits>=2", "no_dominant_event", "odd_even_equal", "secondary<3sig", "depth<5%", "rp<2RJ",
          "orbit_outside_star", "duty_cycle<0.15", "duration_ok", "not_sinusoid", "not_at_gap_edges", "centroid<8sig")


def collect(job) -> None:
    """Blind search of one star; saves [(signal, (views, features, dip views) or None)]."""
    truth, files, path = job
    if path.exists():
        return
    star, _, found = search_star({"tic": truth["tic"]}, files)
    out = []
    for rank, (row, sig, _) in enumerate(found):
        signal = {**signal_row(row, sig, rank), **{k: truth[k] for k in ("tic", "ra", "dec", "label", "split")}, "radius": star["radius"], "teff": star["teff"]}
        out.append(({**signal, "match": matches(signal, truth)}, build_signal((signal, list(files.values())))))
    write_atomic(path, pickle.dumps(out))


def fetch_images(job) -> dict | None:
    signal, path = job
    if not path.exists():
        verdict, images = pixel_check_with_images(signal, signal["period"], signal["epoch"], signal["duration"])
        if "error" in verdict:
            log.warning("TIC %s: %s", signal["tic"], verdict["error"])
            return None
        write_atomic(path, pickle.dumps(images))
    return pickle.loads(path.read_bytes())


def fit(model, x, y, train, stop, epochs, rate, seed) -> None:
    """stop: rows for early stopping, or None to keep the last epoch."""
    train, steps = torch.as_tensor(train), max(len(train) // BATCH, 1)
    optimizer = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=epochs * steps, pct_start=0.15)
    rng, best = torch.Generator().manual_seed(seed), (-1.0, None)
    for _ in range(epochs):
        model.train()
        order = train[torch.randperm(len(train), generator=rng)].to(DEVICE)
        for i in range(steps):
            rows = order[i * BATCH:(i + 1) * BATCH]
            batch = {k: v[rows] for k, v in x.items()}
            if torch.rand(1, generator=rng) < 0.5:  # a transit looks the same backwards in time
                batch = {k: v if k == "numbers" else v.flip(-1) for k, v in batch.items()}
            batch["zoom"] = batch["zoom"] + 0.05 * torch.randn_like(batch["zoom"])
            loss = F.cross_entropy(model(**batch), y[rows], label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        if stop is not None:
            score = average_precision_score(y[stop].cpu(), network_score(model, {k: v[stop] for k, v in x.items()}))
            if score > best[0]:
                best = score, {k: v.clone() for k, v in model.state_dict().items()}
    if stop is not None:
        model.load_state_dict(best[1])


def train_networks(x, y, split, searched, kepler_x, kepler_y) -> tuple[list[list[dict]], np.ndarray]:
    """Weights stopped on val and on cal, and the score of every val and cal search signal by the networks that never saw it."""
    y, kepler_y = (torch.from_numpy(v.astype(int)).to(DEVICE) for v in (y, kepler_y))
    train, score, saved = np.flatnonzero(split == "train"), np.zeros(len(split)), {"val": [], "cal": []}
    for seed in SEEDS:
        torch.manual_seed(seed)
        kepler = MultiViewCNN(with_dips=False).to(DEVICE)
        fit(kepler, kepler_x, kepler_y, np.arange(len(kepler_y)), None, 12, 1e-3, seed)
        for stop, judge in (("val", "cal"), ("cal", "val")):
            torch.manual_seed(seed)
            model = MultiViewCNN().to(DEVICE)
            model.start_from(kepler)
            fit(model, x, y, train, np.flatnonzero((split == stop) & searched), 25, 5e-4, seed)
            rows = np.flatnonzero((split == judge) & searched)
            score[rows] += network_score(model, {k: v[rows] for k, v in x.items()}) / len(SEEDS)
            saved[stop].append({k: v.cpu() for k, v in model.state_dict().items()})
        log.info("networks of seed %d trained", seed)
    return list(saved.values()), score


def fit_trees(x: np.ndarray, y: np.ndarray) -> list:
    return [HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=s).fit(x, y) for s in SEEDS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planets", type=int, default=194, help="val and calibration planets to find; the earlier models found 189 of 240")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpu", action="store_true", help="search on the GPU")
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--models-dir", type=Path, default=Path("models/tess"))
    ap.add_argument("--results", type=Path, default=Path("results/tess"))
    a = ap.parse_args()
    if (a.models_dir / FILE).exists():
        sys.exit(f"{a.models_dir / FILE} exists; move it away to train again")

    stars = pd.read_csv(a.results / "signals.csv").query("split != 'test'")
    folder, sectors, found_dir, image_dir = a.cache / "lightcurves", nearest_sectors(a.cache / "lightcurves"), a.cache / "searched", a.cache / "searched_images"
    found_dir.mkdir(exist_ok=True)
    image_dir.mkdir(exist_ok=True)
    files = {t: {s: str(next(folder.glob(f"*_{t:016d}-s{s:04d}_*"))) for s in sorted(sectors[t])[:4]} for t in stars["tic"]}
    with ProcessPoolExecutor(a.workers, initializer=use_gpu if a.gpu else None, initargs=(Lock(),) if a.gpu else ()) as pool:
        list(pool.map(collect, [(r, files[r["tic"]], found_dir / f"{r['tic']}.pkl") for r in stars.to_dict("records")]))
        catalogue = [(r, b) for r, b in zip(stars.query("split == 'train'").to_dict("records"), pool.map(
            build_signal, [(r, list(files[r["tic"]].values())) for r in stars.query("split == 'train'").to_dict("records")])) if b is not None]
    signals = [(s, b) for t in stars["tic"] for s, b in pickle.loads((found_dir / f"{t}.pkl").read_bytes()) if b is not None]
    rows = pd.DataFrame([s for s, _ in signals])
    strict = rows["failed"].map(passes_strict).to_numpy() & rows["split"].isin(["val", "cal"]).to_numpy()
    log.info("%d signals found, %d to judge", len(rows), strict.sum())
    images = [None] * len(rows)
    with ThreadPoolExecutor(8) as pool:
        jobs = [(r, image_dir / f"{r['tic']}_{r['rank']}.pkl") for r in rows[strict].to_dict("records")]
        for i, image in zip(np.flatnonzero(strict), pool.map(fetch_images, jobs)):
            images[i] = image

    scaling = np.load(a.models_dir / "feature_scaling.npz")
    scaled = lambda f: ((f - scaling["mean"]) / scaling["std"]).astype(np.float32)
    matched = (rows["match"] != "none") & (rows["snr"] >= MIN_SNR)
    planet = (matched & (rows["label"] == 1)).to_numpy(int)
    n = len(catalogue)
    y = np.r_[[r["label"] for r, _ in catalogue], planet]
    split, searched = np.r_[["train"] * n, rows["split"]], np.arange(len(y)) >= n
    views, features, dips = zip(*(b for _, b in [*catalogue, *signals]))
    features = scaled(np.stack(features))
    table, checks = trees_input(features, dips), checks_input(rows, CHECKS)
    train = split == "train"
    trees = fit_trees(table[train], y[train])
    both = np.column_stack([table[n:], checks])
    check_trees = fit_trees(both[train[n:]], planet[train[n:]])
    kepler = load_split(Path("data/splits/train.csv"), Path("data/processed"))
    networks, network = train_networks(network_input(np.stack(views), features, dips), y, split, searched,
                                       network_input(kepler["views"], scaled(kepler["features"])), kepler["y"])

    base = (trees_score(trees, table[n:]) + trees_score(check_trees, both) + network[n:]) / 3
    inputs = combined_inputs(base, *ImageModel(a.models_dir, a.results / "pixel_vit.json").pixel_score(images))
    combine = LogisticRegression().fit(inputs[strict], planet[strict])
    score = combine.predict_proba(inputs)[:, 1]

    def kept(limit: float) -> dict[str, int]:
        part, hit = rows[strict & (score >= limit)], matched[strict & (score >= limit)]
        return {"planets": part[hit & (part["label"] == 1)]["tic"].nunique(), "false_positives": part[hit & (part["label"] == 0)]["tic"].nunique(), "noise": int((~hit).sum())}

    limit = max((float(t) for t in score[strict] if kept(t)["planets"] >= a.planets), default=None)
    if limit is None:
        sys.exit(f"only {kept(0)['planets']} planets can be found; lower --planets")
    joblib.dump({"trees": trees, "check_trees": check_trees, "checks": list(CHECKS), "networks": networks, "combine": combine, "limit": limit}, a.models_dir / FILE)
    log.info("limit %.3f keeps %s of the val and calibration stars", limit, kept(limit))


if __name__ == "__main__":
    main()
