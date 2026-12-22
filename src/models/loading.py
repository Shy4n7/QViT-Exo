"""Rebuild a model from its checkpoint, reading the input sizes from the weights."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.quantum_vit import ExoplanetQuantumViT
from src.models.vit_model import ExoplanetViT


def load_vit_checkpoint(path: str, model_type: str, quantum_mode: str = "qonn_attn") -> torch.nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=True)
    shape = dict(
        pretrained=False,
        regression_head="reg_head.weight" in state,
        in_chans=state["backbone.patch_embed.proj.weight"].shape[1],
        aux_dim=state["aux_mlp._net.0.weight"].shape[1],
    )
    if model_type == "quantum":
        model = ExoplanetQuantumViT(quantum_mode=quantum_mode, **shape)
    else:
        model = ExoplanetViT(**shape)
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def predict_planet_probability(model: torch.nn.Module, dataset, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval().to(device)
    out = []
    for image, features, _ in DataLoader(dataset, batch_size=batch_size):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, _ = model(image.to(device), features.to(device))
        out.append(logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)
