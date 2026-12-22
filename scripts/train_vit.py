"""Fine-tune the classical ViT.

python scripts/train_vit.py --train-csv data/splits/train.csv --val-csv data/splits/val.csv --data-dir data/processed
Add --kfold for cross-validation (no --val-csv needed) and --no-wandb to skip logging to W&B.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.models.vit_model import ExoplanetViT
from src.training.session import run_training, training_parser
from src.utils.config import load_config
from src.utils.reproducibility import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")


def main() -> None:
    args = training_parser(__doc__, _REPO_ROOT / "configs" / "vit_config.yaml").parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    model = ExoplanetViT(**{k: cfg[k] for k in ("pretrained", "regression_head", "freeze_backbone", "aux_dim", "in_chans")})
    run_training(model, cfg, args)


if __name__ == "__main__":
    main()
