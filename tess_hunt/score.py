"""Scoring: a transparent classical baseline, plus an optional QViT-Exo hook.

The baseline is not a trained classifier. It turns the vetting results into a
0-1 number so signals can be ranked; a human still looks at every survivor.
"""
from __future__ import annotations

import numpy as np


def baseline_score(sig, checks):
    s = 1 / (1 + np.exp(-(sig.snr - 9.0) / 2.0))  # detection strength
    for name, (ok, _val, kind) in checks.items():
        if not ok:
            s *= 0.05 if kind == "hard" else 0.5
    return float(round(s, 3))


class QViTScorer:
    """Planet probability from a trained QViT-Exo checkpoint.

    Needs torch, timm and pennylane, a checkpoint (not in git), and the
    feature_scaling.npz that every training script saves beside it. The model
    is trained on Kepler, so treat its TESS scores as a second opinion.
    """

    def __init__(self, checkpoint, model_type="quantum", quantum_mode="qonn_attn"):
        from src.data.dataset import load_scaling
        from src.models.loading import load_vit_checkpoint

        self.model = load_vit_checkpoint(checkpoint, model_type, quantum_mode)
        self.mean, self.std = load_scaling(checkpoint)

    def __call__(self, time, flux, period, t0, duration, star=None):
        import torch
        from src.data.dataset import resize_for_vit
        from src.data.views import make_views

        views = make_views(time, flux, period, t0, duration, star_radius=(star or {}).get("radius"),
                           star_teff=(star or {}).get("teff"))
        features = ((views.features - self.mean) / self.std).astype(np.float32)
        image = resize_for_vit(torch.from_numpy(views.image)[None])
        with torch.no_grad():
            logits, _ = self.model(image, torch.from_numpy(features)[None])
        return float(logits.softmax(dim=-1)[0, 1])
