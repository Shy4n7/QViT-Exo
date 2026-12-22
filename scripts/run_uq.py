"""Conformal prediction sets for a trained model: coverage and abstention on the test stars.

python scripts/run_uq.py --checkpoint models/vit/best_model.pt --model-type classical
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.data.dataset import ExoplanetDataset, load_scaling, resize_for_vit
from src.models.loading import load_vit_checkpoint, predict_planet_probability
from src.uq.calibration import expected_calibration_error
from src.uq.conformal import prediction_sets, summarise
from src.utils.config import load_config


def plot_sweep(sweep: list[dict], save_path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    target = [1 - r["alpha"] for r in sweep]
    measured = [r["coverage"] for r in sweep]
    low, high = zip(*(r["coverage_95ci"] for r in sweep))
    left.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="target")
    left.fill_between(target, low, high, alpha=0.2, label="95% interval")
    left.plot(target, measured, "o-", label="measured on test")
    left.set(xlabel="target coverage", ylabel="measured coverage")
    left.legend()
    answered = [r for r in sweep if r["fpr_when_confident"] is not None]
    right.plot([r["abstained"] for r in answered], [r["fpr_when_confident"] for r in answered], "o-",
               label="answered samples only")
    right.axhline(sweep[0]["fpr_all"], color="gray", ls="--", label="answering everything")
    right.set(xlabel="share left for a person", ylabel="false positive rate")
    right.legend()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(_REPO_ROOT / "configs" / "uq_config.yaml"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model-type", choices=["quantum", "classical"], required=True)
    p.add_argument("--quantum-mode", choices=["vqc_head", "qonn_attn"], default="qonn_attn")
    p.add_argument("--cal-csv", default="data/splits/cal.csv")
    p.add_argument("--test-csv", default="data/splits/test.csv")
    p.add_argument("--data-dir", default="data/processed")
    args = p.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_vit_checkpoint(args.checkpoint, args.model_type, args.quantum_mode)
    cal, test = (ExoplanetDataset(csv, args.data_dir, resize_for_vit, True, load_scaling(args.checkpoint))
                 for csv in (args.cal_csv, args.test_csv))
    shared = set(cal.stars) & set(test.stars)
    if shared:
        raise SystemExit(f"{len(shared)} stars are in both the calibration and the test file")
    p_cal, p_test = (predict_planet_probability(model, d, device) for d in (cal, test))

    def at(alpha: float) -> dict:
        return {"alpha": alpha, **summarise(prediction_sets(cal.labels, p_cal, p_test, alpha), test.labels, p_test)}

    report = {"n_calibration": len(cal), "n_test": len(test),
              "ece": expected_calibration_error(test.labels, p_test), **at(cfg["alpha"])}
    sweep = [at(a) for a in cfg["sweep_alphas"]]
    results = Path(cfg["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    (results / "uq_report.json").write_text(json.dumps({"report": report, "sweep": sweep}, indent=2))
    plot_sweep(sweep, Path(cfg["figures_dir"]) / "calibration_and_abstention.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
