"""A small network with one branch per kind of evidence, after ExoMiner (Valizadegan et al. 2022)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.data.views import N_FEATURES

BRANCH_OUT = 24
DROPOUT = 0.3


def _out(n_in: int) -> list[nn.Module]:
    return [nn.Flatten(), nn.Linear(n_in, BRANCH_OUT), nn.ReLU(), nn.Dropout(DROPOUT)]


def _branch(n_in: int, *channels: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for n_out in channels:
        layers += [nn.Conv1d(n_in, n_out, 5, padding=2), nn.BatchNorm1d(n_out), nn.ReLU(), nn.MaxPool1d(2)]
        n_in = n_out
    return nn.Sequential(*layers, nn.AdaptiveMaxPool1d(4), *_out(n_in * 4))


class MultiViewCNN(nn.Module):
    """with_dips=False leaves out the TESS-only branches: that version is trained on Kepler first."""

    def __init__(self, with_dips: bool = True) -> None:
        super().__init__()
        self.orbit, self.zoom = _branch(1, 16, 32, 64, 64), _branch(1, 16, 32, 64)
        self.numbers = nn.Sequential(nn.Linear(N_FEATURES, 48), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(48, BRANCH_OUT), nn.ReLU())
        self.with_dips = with_dips
        if with_dips:
            self.odd_even, self.second, self.centroid = _branch(2, 16, 32), _branch(2, 16, 32), _branch(3, 16, 32)
            self.river = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d((1, 2)),
                                       nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(4), *_out(32 * 16))
        self.head = nn.Sequential(nn.Linear(BRANCH_OUT * (7 if with_dips else 3), 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 2))

    def forward(self, orbit, zoom, numbers, dips=None, river=None) -> torch.Tensor:
        parts = [self.orbit(orbit), self.zoom(zoom), self.numbers(numbers)]
        if self.with_dips:
            parts += [self.odd_even(dips[:, 1:3]), self.second(dips[:, 3:5]), self.centroid(dips[:, 5:8]), self.river(river)]
        return self.head(torch.cat(parts, dim=1))

    def start_from(self, kepler: "MultiViewCNN") -> None:
        """Copy every layer that has the same shape; the head and the new branches start fresh."""
        own = self.state_dict()
        self.load_state_dict({**own, **{k: v for k, v in kepler.state_dict().items() if own[k].shape == v.shape}})
