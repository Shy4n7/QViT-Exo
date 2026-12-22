"""Precision-recall, reliability and operating point of trained models, side by side.

Each threshold is chosen on the validation stars and measured on the test stars.

python scripts/comparative_analysis.py --classical-model models/vit/best_model.pt \\
    --quantum-model models/quantum_vit/best_model.pt        (either one may be left out)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.data.dataset import ExoplanetDataset, load_scaling, resize_for_vit
from src.models.loading import load_vit_checkpoint, predict_planet_probability
from src.uq.calibration import expected_calibration_error, threshold_for_recall


def operating_point(y_val: np.ndarray, p_val: np.ndarray, y: np.ndarray, p: np.ndarray, recall: float) -> dict:
    threshold = threshold_for_recall(y_val, p_val, recall)
    flagged = p >= threshold
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "ece": expected_calibration_error(y, p),
        "threshold": threshold,
        "recall": flagged[y == 1].mean(),
        "precision": y[flagged].mean(),
        "false_positive_rate": flagged[y == 0].mean(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classical-model", default=None)
    p.add_argument("--quantum-model", default=None)
    p.add_argument("--quantum-mode", choices=["vqc_head", "qonn_attn"], default="qonn_attn")
    p.add_argument("--val-csv", default="data/splits/val.csv")
    p.add_argument("--test-csv", default="data/splits/test.csv")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--recall", type=float, default=0.95, help="recall the threshold aims for on validation")
    p.add_argument("--output-dir", type=Path, default=Path("results/comparison"))
    args = p.parse_args()
    models = {k: v for k, v in (("classical", args.classical_model), ("quantum", args.quantum_model)) if v}
    if not models:
        p.error("give --classical-model, --quantum-model or both")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))
    rows = {}
    for name, checkpoint in models.items():
        model = load_vit_checkpoint(checkpoint, name, args.quantum_mode)
        val, test = (ExoplanetDataset(csv, args.data_dir, resize_for_vit, True, load_scaling(checkpoint))
                     for csv in (args.val_csv, args.test_csv))
        p_val, p_test = (predict_planet_probability(model, d, device) for d in (val, test))
        rows[name] = operating_point(val.labels, p_val, test.labels, p_test, args.recall)
        precision, recall, _ = precision_recall_curve(test.labels, p_test)
        left.plot(recall, precision, label=f"{name} (PR-AUC {rows[name]['pr_auc']:.3f})")
        fraction, predicted = calibration_curve(test.labels, p_test, n_bins=10)
        right.plot(predicted, fraction, "o-", label=f"{name} (ECE {rows[name]['ece']:.3f})")
    left.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1), title="Test stars")
    right.plot([0, 1], [0, 1], "k--", lw=1)
    right.set(xlabel="predicted planet probability", ylabel="planet fraction", title="Reliability")
    left.legend()
    right.legend()
    fig.savefig(args.output_dir / "comparison.png", dpi=150, bbox_inches="tight")
    table = pd.DataFrame(rows).T
    table.to_csv(args.output_dir / "metrics_comparison.csv", index_label="model")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
