"""Regressions: best epoch is scored, folds keep stars together, scaling follows the checkpoint."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.catalog import halve_by_star
from src.data.dataset import SCALING_FILE, ExoplanetDataset, load_scaling, resize_for_vit
from src.training.vit_trainer import EpochMetrics, ViTTrainer

CONFIG = dict(lr=1e-3, patience=5, max_epochs=3, min_delta=0.0, batch_size=4, seed=0)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 2)

    def forward(self, image, features):
        return self.layer(features), None


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for i in range(24):
        name = f"K{i:05d}.01"
        folder = tmp_path / name.replace(".", "_")
        folder.mkdir()
        np.save(folder / "image.npy", np.zeros((1, 4, 4), np.float32))
        np.save(folder / "features.npy", np.array([i, 2 * i, 1], np.float32))
        rows.append((name, i // 2, "CONFIRMED" if i // 2 % 2 else "FALSE POSITIVE"))
    csv = tmp_path / "split.csv"
    pd.DataFrame(rows, columns=["kepoi_name", "kepid", "koi_disposition"]).to_csv(csv, index=False)
    return ExoplanetDataset(str(csv), str(tmp_path))


def test_best_epoch_is_restored(dataset, tmp_path, monkeypatch):
    loader = DataLoader(dataset, batch_size=4)
    trainer = ViTTrainer(Tiny(), loader, loader, CONFIG, str(tmp_path / "ckpt"), use_wandb=False)
    epoch = {"n": 0}

    def fake_epoch():
        epoch["n"] += 1
        torch.nn.init.constant_(trainer._model.layer.weight, epoch["n"])
        return 0.0

    losses = iter([0.5, 0.1, 0.9])
    monkeypatch.setattr(trainer, "_train_one_epoch", fake_epoch)
    monkeypatch.setattr(trainer, "evaluate", lambda _: EpochMetrics(next(losses), 0.5, 0.9, 0.5))
    trainer.train()
    assert (trainer._model.layer.weight == 2).all()


def test_folds_never_share_a_star(dataset, tmp_path, monkeypatch):
    seen = []

    def fake_train(self, max_epochs=None):
        train, val = (set(dataset.stars[l.dataset.indices]) for l in (self._train_loader, self._val_loader))
        seen.append((train, val))

    monkeypatch.setattr(ViTTrainer, "train", fake_train)
    loader = DataLoader(dataset, batch_size=4)
    ViTTrainer(Tiny(), loader, loader, CONFIG, str(tmp_path / "ckpt"), use_wandb=False).kfold_cv(dataset, k=3)
    assert len(seen) == 3 and all(not train & val for train, val in seen)
    assert set.union(*(val for _, val in seen)) == set(dataset.stars)


def test_scaling_is_applied_and_missing_file_is_explained(dataset, tmp_path):
    raw = dataset.features()
    np.savez(tmp_path / SCALING_FILE, mean=raw.mean(0), std=raw.std(0) + 1e-6)
    dataset._scaling = load_scaling(tmp_path / "best_model.pt")
    scaled = np.stack([dataset[i][1].numpy() for i in range(len(dataset))])
    np.testing.assert_allclose(scaled.mean(0), 0, atol=1e-5)
    with pytest.raises(FileNotFoundError, match="Retrain"):
        load_scaling(tmp_path / "elsewhere" / "best_model.pt")


def test_resize_accepts_one_image_or_a_batch():
    image = torch.rand(4, 64, 64)
    assert resize_for_vit(image).shape == (4, 224, 224)
    torch.testing.assert_close(resize_for_vit(image[None])[0], resize_for_vit(image))


def test_halves_share_no_star():
    df = pd.DataFrame({"kepid": np.repeat(np.arange(11), 3), "x": range(33)})
    first, second = halve_by_star(df, 0)
    assert len(first) + len(second) == 33 and not set(first["kepid"]) & set(second["kepid"])
