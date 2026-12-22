import numpy as np
import pytest

from tess_hunt.pixels import CUTOUT, PSF_SIGMA, locate

PERIOD, T0, DURATION = 3.0, 1.0, 0.12
TARGET = (7.2, 6.9)


def scene(dimming_star, depth):
    rng = np.random.default_rng(0)
    time = np.arange(0, 27, 0.0208)
    ys, xs = np.mgrid[:CUTOUT, :CUTOUT]
    dip = np.abs((time - T0 + PERIOD / 2) % PERIOD - PERIOD / 2) < DURATION / 2
    cube = 100 + 20 * np.sin(time / 5)[:, None, None] + rng.normal(0, 1, (len(time), CUTOUT, CUTOUT))
    for star, (x, y) in {"target": TARGET, "neighbour": (10.0, 8.5)}.items():
        light = 1000 * np.exp(-0.5 * ((xs - x) ** 2 + (ys - y) ** 2) / PSF_SIGMA ** 2)
        cube += light * (1 - depth * dip * (star == dimming_star))[:, None, None]
    return time, cube


@pytest.mark.parametrize("star, depth, verdict", [
    ("target", 0.02, "on_target"), ("neighbour", 0.02, "off_target"), ("target", 0.0, "unclear")])
def test_the_dip_is_traced_to_the_star_that_dims(star, depth, verdict):
    assert locate(*scene(star, depth), TARGET, PERIOD, T0, DURATION)["verdict"] == verdict


def test_one_unrelated_eclipse_during_a_transit_does_not_blame_the_neighbour():
    time, cube = scene("target", 0.005)
    ys, xs = np.mgrid[:CUTOUT, :CUTOUT]
    eclipse = np.abs(time - (T0 + 2 * PERIOD)) < DURATION
    cube -= 400 * eclipse[:, None, None] * np.exp(-0.5 * ((xs - 10.0) ** 2 + (ys - 8.5) ** 2) / PSF_SIGMA ** 2)
    assert locate(time, cube, TARGET, PERIOD, T0, DURATION)["verdict"] == "on_target"


def test_cloud_reader_returns_the_right_pixels(monkeypatch):
    from astropy.wcs import WCS

    from tess_hunt import cloud_pixels as cloud

    frames, columns, rows, first = 6, 40, 30, 100
    stored = np.arange(rows * columns * frames * 2, dtype=">f4").reshape(rows, columns, frames, 2)
    content = b"x" * first + stored.tobytes()
    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crpix, wcs.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [21.2, 11.4], [-0.005, 0.005]
    wcs.wcs.crval = [50.0, 10.0]
    cube = {"url": "u", "first": first, "planes": 2, "frames": frames, "columns": columns, "rows": rows, "wcs": wcs,
            "time": np.arange(frames, dtype=float), "quality": np.array([0, 0, 1, 0, 0, 0])}
    monkeypatch.setattr(cloud, "_cube", lambda *a: cube)
    monkeypatch.setattr(cloud, "_piece", lambda url, start, end: content[start:end])
    monkeypatch.setattr(cloud, "PIECE", 77)
    time, flux, (x, y) = cloud.fetch_cutout(50.0, 10.0, 1, 1, 1, 5)
    left, bottom = round(20.2 - 2.5), round(10.4 - 2.5)
    assert time.tolist() == [0, 1, 3, 4, 5]
    assert np.array_equal(flux[2], stored[bottom:bottom + 5, left:left + 5, 3, 0])
    assert np.allclose([x, y], [20.2 - left, 10.4 - bottom])


def test_cloud_reader_ignores_missing_distortion_terms(monkeypatch):
    import io

    from astropy.io import fits

    from tess_hunt import cloud_pixels as cloud

    n = 4
    values = {"TSTART": np.arange(n, dtype=float), "TSTOP": np.arange(n) + 1.0, "CRVAL1": [np.nan, 50.0, 50.0, 50.0],
              "CD1_1": np.full(n, 0.005), "A_5_0": np.full(n, np.nan)}
    columns = [fits.Column(k, "D", array=v) for k, v in values.items()]
    columns.append(fits.Column("DQUALITY", "J", array=[1, 0, 0, 0]))
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(np.zeros((3, 5, n, 2), dtype=np.float32)), fits.BinTableHDU.from_columns(columns)]
    content = io.BytesIO()
    fits.HDUList(hdus).writeto(content)
    monkeypatch.setattr(cloud, "_piece", lambda url, start, end: content.getvalue()[start:end])
    found = cloud._describe("u")
    header = fits.Header.fromstring(found["wcs"])
    assert "A_5_0" not in header and header["CRVAL1"] == 50.0
    assert (found["frames"], found["columns"], found["rows"]) == (n, 5, 3)
    assert found["time"].tolist() == [0.5, 1.5, 2.5, 3.5]
