"""Small Vision Transformer for 15x15 TESS pixel images."""
from __future__ import annotations

import torch
from torch import nn


class PixelViT(nn.Module):
    """3x3-pixel patches, so 25 tokens and a class token. About 60 thousand weights."""

    def __init__(self, channels: int = 3, size: int = 15, patch: int = 3, dim: int = 48, depth: int = 3, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.patches = nn.Conv2d(channels, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Parameter(torch.randn(1, (size // patch) ** 2 + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patches(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], 1) + self.position
        return self.head(self.encoder(tokens)[:, 0]).squeeze(1)


class PixelCNN(nn.Module):
    """Ordinary baseline of similar size."""

    def __init__(self, channels: int = 3, dim: int = 40, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(dim, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.GELU(),
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(dim * 49, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)
