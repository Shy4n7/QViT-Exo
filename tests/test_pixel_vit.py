import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_pixel_inputs import pick_sector
from train_pixel_vit import train

from tess_hunt.image_model import ImageModel, combined_inputs, predict, to_input


def sample(rng, on_target):
    y, x = np.mgrid[:15, :15]
    tx, ty = (7.0, 7.0) if on_target else rng.uniform(2, 5, 2)
    spot = 20 * np.exp(-0.5 * ((x - tx) ** 2 + (y - ty) ** 2) / 0.85 ** 2)
    return to_input({"difference": spot + rng.normal(0, 1, (15, 15)), "noise": np.ones((15, 15)),
                     "average": 100 + spot, "target": np.array([7.0, 7.0])})


def test_vit_learns_whether_the_dip_is_on_the_target():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 150)
    x = np.stack([sample(rng, bool(v)) for v in y])
    model = train("pixel_vit", 0, x[:200], y[:200], x[200:], y[200:])
    assert ((predict(model, x[200:]) > 0.5) == y[200:]).mean() > 0.9


def test_missing_pixels_leave_the_other_score_alone():
    a = combined_inputs(np.array([0.7, 0.7]), np.array([0.99, 0.01]), np.array([False, False]))
    assert (a[0] == a[1]).all()


def test_earliest_sector_with_two_transits_is_used():
    signal = {"epoch": 1326.0, "period": 20.0}
    assert pick_sector([1, 2, 30], signal) in (1, 2)
    assert pick_sector([5, 60], {"epoch": 1326.0, "period": 3.0}) == 5


def test_image_model_raises_and_lowers_the_light_curve_score(tmp_path):
    import json

    import torch

    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 150)
    x = np.stack([sample(rng, bool(v)) for v in y])
    torch.save(train("pixel_cnn", 0, x[:200], y[:200], x[200:], y[200:]).state_dict(), tmp_path / "pixel_cnn_seed0.pt")
    report = {"chosen": "pixel_cnn", "weights": {"trees_cnn": 1.0, "pixels": 1.0, "intercept": 0.0},
              "trees_cnn_and_pixels": {"threshold": 0.3}}
    (tmp_path / "r.json").write_text(json.dumps(report))
    model = ImageModel(tmp_path, tmp_path / "r.json", seeds=(0,))
    spot = lambda tx, ty: {"difference": 20 * np.exp(-0.5 * ((np.mgrid[:15, :15][1] - tx) ** 2 + (np.mgrid[:15, :15][0] - ty) ** 2) / 0.85 ** 2),
                           "noise": np.ones((15, 15)), "average": 100 + rng.normal(0, 1, (15, 15)), "target": (7.0, 7.0)}
    on, off, none = model.combine(np.array([0.6, 0.6, 0.6]), [spot(7, 7), spot(3, 3), None])
    assert on > none > off and np.isclose(none, 0.6)
