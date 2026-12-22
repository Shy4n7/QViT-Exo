"""Does a small ViT on the pixel images help to tell planets from false positives?

Trained on the TESS training stars of scripts/train_tess.py. Validation stars
choose the epoch and the architecture (ViT or a CNN of similar size),
calibration stars fit how its score is combined with the trees + CNN average,
and the test stars are scored once.

python scripts/build_pixel_inputs.py && python scripts/train_pixel_vit.py
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.nn.functional import binary_cross_entropy_with_logits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from src.models.pixel_vit import PixelCNN, PixelViT
from tess_hunt.pixels import CUTOUT, PSF_SIGMA
from train_tess import interval

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("pixel_vit")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"pixel_vit": PixelViT, "pixel_cnn": PixelCNN}
BATCH, EPOCHS, PATIENCE = 64, 120, 20


def to_input(saved) -> np.ndarray:
    """(3, 15, 15): difference in units of its noise, average image, and where the target is."""
    y, x = np.mgrid[:CUTOUT, :CUTOUT]
    tx, ty = saved["target"]
    average = np.log10(np.clip(saved["average"] - np.min(saved["average"]), 0, None) + 1)
    return np.stack([np.arcsinh(saved["difference"] / saved["noise"]), average / max(average.max(), 1e-6),
                     np.exp(-0.5 * ((x - tx) ** 2 + (y - ty) ** 2) / PSF_SIGMA ** 2)]).astype(np.float32)


def load(rows: pd.DataFrame, folder: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    images, usable, verdicts = np.zeros((len(rows), 3, CUTOUT, CUTOUT), np.float32), np.zeros(len(rows), bool), []
    for i, tic in enumerate(rows["tic"]):
        path, verdict = folder / f"{tic}.npz", "unclear"
        if path.exists():
            saved = np.load(path)
            if saved["usable"]:
                images[i], usable[i], verdict = to_input(saved), True, str(saved["verdict"])
        verdicts.append(verdict)
    return images, usable, verdicts


def turn(x: torch.Tensor) -> torch.Tensor:
    """Random rotation and mirror image: the camera orientation means nothing."""
    x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))
    return x.flip(3) if torch.rand(()) < 0.5 else x


@torch.no_grad()
def predict(model, x: np.ndarray) -> np.ndarray:
    """Mean over the eight orientations."""
    model.eval()
    x = torch.from_numpy(x).to(DEVICE)
    views = [torch.rot90(f, k, (2, 3)) for f in (x, x.flip(3)) for k in range(4)]
    return torch.stack([model(v).sigmoid() for v in views]).mean(0).cpu().numpy()


def train(name: str, seed: int, x, y, val_x, val_y):
    torch.manual_seed(seed)
    model = MODELS[name]().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    x, y = torch.from_numpy(x).to(DEVICE), torch.from_numpy(y.astype(np.float32)).to(DEVICE)
    best, state, since = -1.0, None, 0
    for epoch in range(EPOCHS):
        model.train()
        for i in torch.randperm(len(x), device=DEVICE).split(BATCH):
            if len(i) < 2:
                continue
            loss = binary_cross_entropy_with_logits(model(turn(x[i])), y[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = average_precision_score(val_y, predict(model, val_x))
        if score > best:
            best, state, since = score, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= PATIENCE:
                break
    log.info("%s seed %d: val PR-AUC %.3f after %d epochs", name, seed, best, epoch + 1)
    model.load_state_dict(state)
    return model


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def combined_inputs(base: np.ndarray, pixel: np.ndarray, usable: np.ndarray) -> np.ndarray:
    return np.column_stack([logit(base), np.where(usable, logit(pixel), 0.0)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results/tess"))
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--models-dir", type=Path, default=Path("models/tess"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()

    rows = pd.read_csv(a.results / "signals.csv")
    images, usable, verdicts = load(rows, a.cache / "pixels")
    part = {n: np.flatnonzero(rows["split"] == n) for n in ("train", "val", "cal", "test")}
    y = {n: rows["label"].to_numpy(int)[i] for n, i in part.items()}
    ok = {n: usable[i] for n, i in part.items()}
    log.info("usable pixels: %s", {n: f"{ok[n].sum()}/{len(ok[n])}" for n in part})

    fit, val = part["train"][ok["train"]], part["val"][ok["val"]]
    pixel, val_pr = {}, {}
    for name in MODELS:
        models = [train(name, s, images[fit], y["train"][ok["train"]], images[val], y["val"][ok["val"]]) for s in a.seeds]
        for s, model in zip(a.seeds, models):
            torch.save(model.state_dict(), a.models_dir / f"{name}_seed{s}.pt")
        pixel[name] = {n: np.mean([predict(m, images[part[n]]) for m in models], axis=0) for n in ("val", "cal", "test")}
        val_pr[name] = average_precision_score(y["val"][ok["val"]], pixel[name]["val"][ok["val"]])
    chosen = max(val_pr, key=val_pr.get)

    mode = json.loads((a.results / "results.json").read_text())["chosen_mode"]
    base = {n: np.mean([np.load(a.results / f"{arm}_{mode[arm]}_seed{s}.npz")[n] for arm in ("boosted_trees", "cnn") for s in a.seeds], axis=0)
            for n in ("val", "cal", "test")}
    combine = LogisticRegression().fit(combined_inputs(base["cal"], pixel[chosen]["cal"], ok["cal"]), y["cal"])
    both = {n: combine.predict_proba(combined_inputs(base[n], pixel[chosen][n], ok[n]))[:, 1] for n in base}

    def at_95_recall(score):
        threshold = np.quantile(score["val"][y["val"] == 1], 0.05)
        return {"recall": float((score["test"][y["test"] == 1] >= threshold).mean()),
                "false_positive_rate": float((score["test"][y["test"] == 0] >= threshold).mean())}

    test, seen, rule = y["test"], ok["test"], np.array(verdicts)[part["test"]]
    # the fixed rule blames a neighbour for some planets; compare at the same cost in planets
    lost = float((rule[(test == 1) & seen] == "off_target").mean())
    false_alarm, caught, _ = roc_curve(1 - test[seen], 1 - pixel[chosen]["test"][seen])
    results = {
        "usable": {n: [int(v.sum()), len(v)] for n, v in ok.items()}, "val_pr_auc": val_pr, "chosen": chosen,
        "pixels_alone": {n: {"roc_auc": roc_auc_score(test[seen], p["test"][seen]), "roc_auc_95ci": interval(test[seen], p["test"][seen])}
                         for n, p in pixel.items()},
        "against_fixed_rule": {"planets_lost": lost, "rule_catches": float((rule[(test == 0) & seen] == "off_target").mean()),
                               "model_catches": float(np.interp(lost, false_alarm, caught))},
        "trees_cnn": {"roc_auc": roc_auc_score(test, base["test"]), **at_95_recall(base)},
        "trees_cnn_and_pixels": {"roc_auc": roc_auc_score(test, both["test"]), **at_95_recall(both)},
        "gain_roc_auc": roc_auc_score(test, both["test"]) - roc_auc_score(test, base["test"]),
        "gain_95ci": interval(test, both["test"], base["test"]),
        "weights": {"trees_cnn": float(combine.coef_[0, 0]), "pixels": float(combine.coef_[0, 1]), "intercept": float(combine.intercept_[0])}}
    (a.results / "pixel_vit.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"tic": rows["tic"].to_numpy()[part["test"]], "is_planet": test, "usable": seen, "rule": rule, "trees_cnn": base["test"],
                  **{n: p["test"] for n, p in pixel.items()}, "combined": both["test"]}).to_csv(a.results / "pixel_vit_test.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
