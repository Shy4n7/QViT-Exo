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
    """Scores a folded light curve with a trained QViT-Exo checkpoint.

    Needs the repo's model code, torch, timm and pennylane, and a checkpoint
    (models/quantum_vit/best_model.pt is not in git). The model was trained on
    Kepler DR25, so treat its TESS scores as a second opinion, not a verdict.
    """

    def __init__(self, checkpoint, model_type="quantum", quantum_mode="qonn_attn"):
        import sys
        from pathlib import Path

        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from src.models.quantum_vit import ExoplanetQuantumViT
        from src.models.vit_model import ExoplanetViT

        if model_type == "quantum":
            m = ExoplanetQuantumViT(quantum_mode=quantum_mode, pretrained=False, regression_head=True)
        else:
            m = ExoplanetViT(pretrained=False, regression_head=True)
        m.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = m.eval()
        self.torch = torch

    def __call__(self, time, flux, period, t0):
        import torch.nn.functional as F
        from src.data.auxiliary import extract_auxiliary
        from src.data.imaging import generate_image_pair
        from src.data.preprocess import preprocess_pipeline

        torch = self.torch
        plc = preprocess_pipeline(time, flux, period=period, epoch=t0)
        img = torch.from_numpy(generate_image_pair(plc.flux)).unsqueeze(0)
        img = F.interpolate(img, size=(224, 224), mode="bicubic", align_corners=False)
        aux = extract_auxiliary(time, flux, period, t0)
        arr = np.nan_to_num(np.asarray(aux.to_array() if hasattr(aux, "to_array") else aux, np.float32))
        with torch.no_grad():
            out = self.model(img, torch.from_numpy(arr).unsqueeze(0))
        logit = out[0] if isinstance(out, (tuple, list)) else out
        return float(torch.sigmoid(logit.flatten()[0]))
