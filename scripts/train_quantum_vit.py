"""Fine-tune the ViT with a simulated 4-qubit layer.

python scripts/train_quantum_vit.py --train-csv data/splits/train.csv --val-csv data/splits/val.csv \\
    --data-dir data/processed --quantum-mode qonn_attn
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.models.quantum_vit import ExoplanetQuantumViT
from src.training.session import run_training, training_parser
from src.training.vit_trainer import ViTTrainer
from src.utils.config import load_config
from src.utils.reproducibility import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

_BARREN_PLATEAU_CONSECUTIVE = 3   # warn after N epochs below threshold


class BarrenPlateauMonitor:
    """Tracks quantum parameter gradient variance across epochs.

    Computes variance of gradients for quantum circuit parameters only.
    When variance stays below ``threshold`` for ``patience`` consecutive
    epochs, logs a warning (barren plateau suspected).

    Parameters
    ----------
    quantum_params : iterable of Parameter  Quantum-only parameters.
    threshold      : float  Gradient variance below this → plateau warning.
    patience       : int    Consecutive epochs below threshold to trigger warn.
    """

    def __init__(
        self,
        quantum_params: list[nn.Parameter],
        threshold: float = 1e-6,
        patience: int = _BARREN_PLATEAU_CONSECUTIVE,
    ) -> None:
        self._params = quantum_params
        self._threshold = threshold
        self._patience = patience
        self._below_count = 0
        self.history: list[float] = []
        self._batches: list[float] = []

    def observe(self) -> None:
        """Record the gradient variance of the current batch, after its backward pass."""
        grads = [p.grad.flatten() for p in self._params if p.grad is not None]
        if grads:
            self._batches.append(torch.cat(grads).var().item())

    def step(self) -> float:
        """Close an epoch: mean variance over its batches, or 0.0 if there were no gradients."""
        if not self._batches:
            self.observe()
        if not self._batches:
            return 0.0
        variance = sum(self._batches) / len(self._batches)
        self._batches = []
        self.history.append(variance)

        if variance < self._threshold:
            self._below_count += 1
            if self._below_count >= self._patience:
                logger.warning(
                    "Barren plateau suspected: quantum gradient variance "
                    "%.2e < %.2e for %d consecutive epochs. "
                    "Consider switching to qonn_attn or reducing n_qubits.",
                    variance,
                    self._threshold,
                    self._patience,
                )
        else:
            self._below_count = 0

        return variance


class QuantumViTTrainer(ViTTrainer):
    """ViTTrainer that also watches the gradients of the quantum layer."""

    def __init__(self, model: ExoplanetQuantumViT, *args, **kwargs) -> None:
        super().__init__(model, *args, **kwargs)
        self._plateau_monitor = BarrenPlateauMonitor(
            model.quantum_parameters, self._config.get("barren_plateau_threshold", 1e-6))

    def _after_backward(self) -> None:
        self._plateau_monitor.observe()

    def _train_one_epoch(self) -> float:
        loss = super()._train_one_epoch()
        logger.info("quantum gradient variance %.2e", self._plateau_monitor.step())
        return loss


def main() -> None:
    parser = training_parser(__doc__, _REPO_ROOT / "configs" / "quantum_vit_config.yaml")
    parser.add_argument("--quantum-mode", choices=["vqc_head", "qonn_attn"], default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    model = ExoplanetQuantumViT(
        quantum_mode=args.quantum_mode or cfg["quantum_mode"],
        **{k: cfg[k] for k in ("n_qubits", "n_quantum_layers", "pretrained", "regression_head",
                               "freeze_backbone", "aux_dim", "in_chans")},
    )
    run_training(model, cfg, args, QuantumViTTrainer)


if __name__ == "__main__":
    main()
