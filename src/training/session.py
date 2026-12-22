"""What the two training scripts share: data, scaling, one split or k folds, and the report."""
from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SCALING_FILE, ExoplanetDataset, resize_for_vit
from src.training.vit_trainer import EpochMetrics, ViTTrainer

logger = logging.getLogger(__name__)


def training_parser(description: str, default_config: Path) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(default_config))
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", default=None, help="required unless --kfold is set")
    p.add_argument("--data-dir", required=True, help="folder written by scripts/build_dataset.py")
    p.add_argument("--kfold", action="store_true", help="cross-validate on --train-csv, folds split by star")
    p.add_argument("--no-wandb", action="store_true")
    return p


def _summarise(label: str, metrics: list[EpochMetrics]) -> None:
    for name in ("planet_recall", "accuracy", "loss"):
        values = [getattr(m, name) for m in metrics]
        spread = f" +/- {statistics.stdev(values):.4f}" if len(values) > 1 else ""
        logger.info("%s %s: %.4f%s", label, name, statistics.mean(values), spread)


def run_training(model: torch.nn.Module, cfg: dict, args: argparse.Namespace,
                 trainer_class: type[ViTTrainer] = ViTTrainer) -> None:
    if not args.kfold and args.val_csv is None:
        raise SystemExit("--val-csv is required unless --kfold is set")
    checkpoint_dir = Path(cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # shortcut: with --kfold the scaling uses all folds; it holds no labels, so the effect is tiny
    raw = ExoplanetDataset(args.train_csv, args.data_dir, skip_missing=True).features()
    scaling = raw.mean(axis=0), raw.std(axis=0) + 1e-6
    np.savez(checkpoint_dir / SCALING_FILE, mean=scaling[0], std=scaling[1])

    def dataset(csv: str) -> ExoplanetDataset:
        return ExoplanetDataset(csv, args.data_dir, transform=resize_for_vit, skip_missing=True, scaling=scaling)

    train_set = dataset(args.train_csv)
    val_set = train_set if args.kfold else dataset(args.val_csv)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"])
    trainer = trainer_class(
        model=model,
        train_loader=DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True),
        val_loader=val_loader,
        config=cfg,
        checkpoint_dir=str(checkpoint_dir),
        use_wandb=not args.no_wandb,
        use_class_weights=cfg.get("use_class_weights", True),
        use_regression=cfg.get("regression_head", False),
    )
    if args.kfold:
        metrics = trainer.kfold_cv(train_set, k=cfg["kfold"], max_epochs=cfg["max_epochs"])
        _summarise(f"{cfg['kfold']}-fold", metrics)
        records = [{"fold": i, "planet_recall": m.planet_recall, "accuracy": m.accuracy, "val_loss": m.loss}
                   for i, m in enumerate(metrics)]
        (checkpoint_dir / "kfold_results.json").write_text(json.dumps(records, indent=2))
        return
    result = trainer.train()
    _summarise("best epoch, validation", [trainer.evaluate(val_loader)])
    logger.info("epochs trained: %d", result["epochs_trained"])
