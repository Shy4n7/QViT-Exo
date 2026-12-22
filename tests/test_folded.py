import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_triceratops import verdict
from tess_hunt.folded import aperture_pixels, file_name, save_folded


def test_candidate_is_folded_and_saved(tmp_path):
    rng = np.random.default_rng(0)
    time = np.arange(0, 27, 1 / 144)
    sig = SimpleNamespace(period=3.0, t0=1.0, duration=0.2, depth=0.01)
    in_transit = np.abs((time - 1.0 + 1.5) % 3.0 - 1.5) < 0.1
    flat = 1 + rng.normal(0, 1e-3, len(time)) - 0.01 * in_transit
    image = fits.ImageHDU(np.array([[1, 3], [1, 3]], np.int32), name="APERTURE")
    image.header["CRVAL1P"], image.header["CRVAL2P"] = 100, 200
    fits.HDUList([fits.PrimaryHDU(), image]).writeto(tmp_path / "lc.fits")
    save_folded(tmp_path, {"tic": 7, "sector": 12}, str(tmp_path / "lc.fits"), sig, time, flat)
    saved = json.loads((tmp_path / file_name(7, 3.0)).read_text())
    assert saved["aperture"] == [[101, 200], [101, 201]]
    phase, flux = np.array(saved["time"]), np.array(saved["flux"])
    assert abs(flux[np.abs(phase) < 0.08].mean() - 0.99) < 5e-4 and abs(flux[np.abs(phase) > 0.12].mean() - 1) < 5e-4
    assert 1e-4 < saved["error"] < 1e-3


def test_light_curve_without_aperture(tmp_path):
    fits.HDUList([fits.PrimaryHDU()]).writeto(tmp_path / "lc.fits")
    assert aperture_pixels(tmp_path / "lc.fits") is None


def test_verdict():
    assert verdict(0.001, 1e-5) == "likely a planet"
    assert verdict(0.001, 0.01) == "unclear"
    assert verdict(0.9, 0.5) == "likely a neighbour"
    assert verdict(0.9, 0.0) == "likely a false positive"
    assert verdict(float("nan"), 0.0) == "unknown"
