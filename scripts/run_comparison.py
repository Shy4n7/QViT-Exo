"""Does the model work, and does the quantum layer help? One controlled experiment.

Arms (same data, same training recipe, several seeds each):
    boosted_trees   gradient boosting on the measured features only
    cnn             1D CNN on the whole-orbit and zoomed curves + features
    trees_cnn       average of the two above; nothing extra is trained
    vit_classical   ViT-B/16 on the images + features
    vit_quantum     the same ViT + 4-qubit residual layer
    vit_control     the same ViT + an ordinary layer of the same shape as the quantum one

Rules that keep the result honest:
    - train / val / calibration / test share no star
    - epoch and threshold are chosen on val, the conformal quantile on calibration
    - the recommended model is the simplest one within 0.005 val PR-AUC of the best
    - test is only scored after an arm has finished training

python scripts/run_comparison.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import SCALING_FILE, resize_for_vit
from src.data.views import LOCAL_BINS, N_FEATURES
from src.models.baseline_cnn import BaselineCNN
from src.models.quantum_vit import ExoplanetQuantumViT
from src.models.vit_model import AuxMLP, ExoplanetViT
from src.uq.calibration import expected_calibration_error, threshold_for_recall
from src.uq.conformal import prediction_sets, summarise

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("comparison")

RECIPES = {
    "cnn": dict(epochs=40, batch=64, lr=5e-4, patience=8),
    "vit": dict(epochs=10, batch=16, lr=3e-5, patience=3),
}
TARGET_RECALL = 0.95
SIMPLEST_FIRST = ("boosted_trees", "cnn", "trees_cnn", "vit_classical", "vit_control", "vit_quantum")
TIE_MARGIN = 0.005
ALPHA = 0.10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CNNWithFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cnn = BaselineCNN(use_local_view=True)
        self.whole, self.zoom, self.aux = cnn._global_branch, cnn._local_branch, AuxMLP(N_FEATURES)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * 2 + 32, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, views, features):
        whole = self.whole(views[:, :1]).mean(dim=2)
        zoom = self.zoom(views[:, 1:, :LOCAL_BINS]).mean(dim=2)
        return self.head(torch.cat([whole, zoom, self.aux(features)], dim=1)), None


def build(arm: str) -> nn.Module:
    if arm == "cnn":
        return CNNWithFeatures()
    shape = dict(pretrained=True, regression_head=False, aux_dim=N_FEATURES, in_chans=4)
    if arm == "vit_classical":
        return ExoplanetViT(**shape)
    model = ExoplanetQuantumViT(quantum_mode="qonn_attn", **shape)
    if arm == "vit_control":
        model.qonn.qlayer = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
    return model


def load_split(csv: Path, data_dir: Path) -> dict:
    df = pd.read_csv(csv)
    folders = [data_dir / n.replace(".", "_") for n in df["kepoi_name"]]
    present = np.array([(f / "features.npy").exists() for f in folders])
    df = df[present].reset_index(drop=True)
    folders = [f for f, p in zip(folders, present) if p]

    def stack(name, dtype):
        return np.stack([np.load(f / name).astype(dtype) for f in folders])

    return {"y": (df["koi_disposition"] == "CONFIRMED").to_numpy(int), "star": df["kepid"].to_numpy(),
            "koi": df["kepoi_name"].to_numpy(), "image": stack("image.npy", np.float16),
            "views": stack("views.npy", np.float16), "features": stack("features.npy", np.float32)}


def batch_inputs(split: dict, index: np.ndarray, arm: str, rng: np.random.Generator | None):
    key = "views" if arm == "cnn" else "image"
    x = torch.from_numpy(split[key][index]).to(DEVICE).float()
    if rng is not None and rng.random() < 0.5:  # a transit looks the same played backwards
        if arm == "cnn":
            x = torch.stack([x[:, 0].flip(-1), F.pad(x[:, 1, :LOCAL_BINS].flip(-1), (0, x.shape[-1] - LOCAL_BINS))], dim=1)
        else:
            x = x.flip(-1, -2)
    if arm != "cnn":
        x = resize_for_vit(x)
    return x, torch.from_numpy(split["features"][index]).to(DEVICE)


@torch.no_grad()
def predict(model: nn.Module, split: dict, arm: str) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(split["y"]), 32):
        x, aux = batch_inputs(split, np.arange(i, min(i + 32, len(split["y"]))), arm, None)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits, _ = model(x, aux)
        out.append(logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def train(arm: str, seed: int, train_set: dict, val_set: dict, checkpoint: Path,
          start: Path | None = None) -> nn.Module:
    recipe = RECIPES["cnn" if arm == "cnn" else "vit"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(arm).to(DEVICE)
    if start is not None:
        model.load_state_dict(torch.load(start, map_location=DEVICE, weights_only=True))
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.01)
    n = len(train_set["y"])
    steps = recipe["epochs"] * (n // recipe["batch"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, recipe["lr"], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    labels = torch.from_numpy(train_set["y"]).to(DEVICE)

    best, stale = -1.0, 0
    for epoch in range(recipe["epochs"]):
        model.train()
        order = rng.permutation(n)
        for i in range(n // recipe["batch"]):
            index = order[i * recipe["batch"]:(i + 1) * recipe["batch"]]
            x, aux = batch_inputs(train_set, index, arm, rng)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits, _ = model(x, aux)
            loss = F.cross_entropy(logits.float(), labels[index])
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
        score = average_precision_score(val_set["y"], predict(model, val_set, arm))
        log.info("%s seed %d epoch %d val PR-AUC %.4f", arm, seed, epoch, score)
        if score > best:
            best, stale = score, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= recipe["patience"]:
                break
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    return model


def evaluate(val, cal, test, pv, pc, pt) -> dict:
    y, chosen = test["y"], threshold_for_recall(val["y"], pv, TARGET_RECALL)
    flagged = pt >= chosen
    tp = int((flagged & (y == 1)).sum())
    return {"pr_auc": average_precision_score(y, pt), "roc_auc": roc_auc_score(y, pt),
            "threshold": chosen, "recall": tp / int(y.sum()), "precision": tp / max(int(flagged.sum()), 1),
            "ece": expected_calibration_error(y, pt), "false_positive_rate": float(flagged[y == 0].mean()),
            "conformal": summarise(prediction_sets(cal["y"], pc, pt, ALPHA), y, pt)}


def bootstrap(test: dict, a: np.ndarray, b: np.ndarray | None = None, n=2000) -> list[float]:
    """95% interval for PR-AUC of a, or of a minus b, resampling whole stars."""
    groups = pd.Series(np.arange(len(test["star"]))).groupby(test["star"]).apply(np.array).to_list()
    rng, out = np.random.default_rng(0), []
    for _ in range(n):
        index = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        value = average_precision_score(test["y"][index], a[index])
        out.append(value - (average_precision_score(test["y"][index], b[index]) if b is not None else 0))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/viability"))
    ap.add_argument("--models-dir", type=Path, default=Path("models/viability"))
    ap.add_argument("--arms", nargs="+", default=["boosted_trees", "cnn", "vit_classical", "vit_quantum", "vit_control"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.models_dir.mkdir(parents=True, exist_ok=True)

    train_set, val, cal, test = (load_split(a.splits_dir / f"{n}.csv", a.data_dir) for n in ("train", "val", "cal", "test"))
    everyone = [set(s["star"]) for s in (train_set, val, cal, test)]
    assert sum(map(len, everyone)) == len(set.union(*everyone)), "a star is in two splits"
    log.info("train %d, val %d, calibration %d, test %d KOIs", *(len(s["y"]) for s in (train_set, val, cal, test)))

    mean, std = train_set["features"].mean(0), train_set["features"].std(0) + 1e-6
    np.savez(a.models_dir / SCALING_FILE, mean=mean, std=std)
    train_set, val, cal, test = ({**s, "features": (s["features"] - mean) / std} for s in (train_set, val, cal, test))

    for arm in a.arms:
        for seed in a.seeds:
            path = a.out / f"{arm}_seed{seed}.npz"
            if path.exists():
                continue
            if arm == "boosted_trees":
                trees = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=seed)
                trees.fit(train_set["features"], train_set["y"])
                joblib.dump(trees, a.models_dir / f"{arm}_seed{seed}.joblib")
                probs = [trees.predict_proba(s["features"])[:, 1] for s in (val, cal, test)]
            else:
                model = train(arm, seed, train_set, val, a.models_dir / f"{arm}_seed{seed}.pt")
                probs = [predict(model, s, arm) for s in (val, cal, test)]
                del model
                torch.cuda.empty_cache()
            np.savez(path, val=probs[0], cal=probs[1], test=probs[2])

    results, ensembles = {"arms": {}, "differences": {}, "test_size": len(test["y"]), "test_planets": int(test["y"].sum())}, {}
    predictions = {arm: [dict(np.load(a.out / f"{arm}_seed{s}.npz")) for s in a.seeds] for arm in a.arms}
    if {"boosted_trees", "cnn"} <= set(a.arms):
        predictions["trees_cnn"] = [{k: (t[k] + c[k]) / 2 for k in t}
                                    for t, c in zip(predictions["boosted_trees"], predictions["cnn"])]
    val_scores = {arm: average_precision_score(val["y"], np.mean([r["val"] for r in runs], axis=0))
                  for arm, runs in predictions.items()}
    results["val_pr_auc"] = val_scores
    results["recommended"] = next(arm for arm in SIMPLEST_FIRST
                                  if arm in val_scores and val_scores[arm] >= max(val_scores.values()) - TIE_MARGIN)
    for arm, runs in predictions.items():
        per_seed = [evaluate(val, cal, test, r["val"], r["cal"], r["test"]) for r in runs]
        pv, pc, pt = (np.mean([r[k] for r in runs], axis=0) for k in ("val", "cal", "test"))
        ensembles[arm] = pt
        results["arms"][arm] = {"ensemble": evaluate(val, cal, test, pv, pc, pt), "pr_auc_95ci": bootstrap(test, pt),
                                "pr_auc_per_seed": [r["pr_auc"] for r in per_seed]}
    for a1, a2 in (("vit_quantum", "vit_classical"), ("vit_quantum", "vit_control"), ("cnn", "boosted_trees"), ("vit_classical", "boosted_trees"),
                   ("trees_cnn", "boosted_trees"), ("vit_classical", "trees_cnn")):
        if a1 in ensembles and a2 in ensembles:
            gap = average_precision_score(test["y"], ensembles[a1]) - average_precision_score(test["y"], ensembles[a2])
            results["differences"][f"{a1} - {a2}"] = {"pr_auc": gap, "95ci": bootstrap(test, ensembles[a1], ensembles[a2])}
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"kepoi_name": test["koi"], "is_planet": test["y"], **ensembles}).to_csv(a.out / "test_predictions.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
