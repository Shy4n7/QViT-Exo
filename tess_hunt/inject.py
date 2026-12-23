"""Put an artificial transiting planet into real light curves."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from .detect import transit_mask
from .mast_fast import read_lc

RSUN_PER_REARTH = 0.009168
LIMB = (0.35, 0.25)  # quadratic limb darkening, typical for Sun-like stars in the TESS band
SUBSTEPS = 9         # per exposure
KEPT_HEADER = ("RADIUS", "TEFF", "CAMERA", "CCD", "RA_OBJ", "DEC_OBJ")


def orbit_in_stellar_radii(period: float, star_radius: float) -> float:
    """Circular orbit; the star's mass is taken equal to its radius in solar units, as in the vetting checks."""
    return 215.03 * (star_radius * (period / 365.25) ** 2) ** (1 / 3) / star_radius


def transit_shape(time, period, t0, planet_ratio, orbit, impact):
    """Relative flux. Overlap of two discs times the star's brightness under the planet's centre, good for small planets."""
    angle = 2 * np.pi * (np.asarray(time, float) - t0) / period
    z = np.hypot(orbit * np.sin(angle), impact * np.cos(angle))
    k, lost = planet_ratio, np.zeros_like(z)
    front = np.cos(angle) > 0
    inside = front & (z <= 1 - k)
    lost[inside] = k ** 2
    edge = front & (z > 1 - k) & (z < 1 + k)
    d = z[edge]
    a = np.arccos(np.clip((d ** 2 + k ** 2 - 1) / (2 * d * k), -1, 1))
    b = np.arccos(np.clip((d ** 2 + 1 - k ** 2) / (2 * d), -1, 1))
    root = np.sqrt(np.clip((1 + k - d) * (d + k - 1) * (d - k + 1) * (d + k + 1), 0, None))
    lost[edge] = (k ** 2 * a + b - root / 2) / np.pi
    mu = np.sqrt(np.clip(1 - np.minimum(z, 1) ** 2, 0, 1))
    brightness = 1 - LIMB[0] * (1 - mu) - LIMB[1] * (1 - mu) ** 2
    return 1 - lost * brightness / (1 - LIMB[0] / 3 - LIMB[1] / 6)


def exposed_transit(time, **planet):
    """Averaged over each exposure."""
    exposure = np.nanmedian(np.diff(time[np.isfinite(time)]))
    offsets = (np.arange(SUBSTEPS) + 0.5) / SUBSTEPS - 0.5
    return np.mean([transit_shape(time + o * exposure, **planet) for o in offsets], axis=0)


def write_with_planet(source: Path, target: Path, known: dict | None, planet: dict) -> None:
    """Copy of a TESS-SPOC light curve with the known signal, if any, cut out and the artificial planet put in."""
    time, flux, quality, centroid, _ = read_lc(source, "TESS-SPOC")
    valid = np.isfinite(time)
    time, flux, quality, centroid = time[valid], flux[valid], quality[valid], [c[valid] for c in centroid]
    flux = flux * exposed_transit(time, **planet)
    if known:
        flux = np.where(transit_mask(time, known["period"], known["epoch"], known["duration"], pad=1.5), np.nan, flux)
    columns = [fits.Column("TIME", "D", array=time), fits.Column("PDCSAP_FLUX", "D", array=flux), fits.Column("QUALITY", "J", array=quality),
               fits.Column("MOM_CENTR1", "D", array=centroid[0]), fits.Column("MOM_CENTR2", "D", array=centroid[1])]
    header, original = fits.Header(), fits.getheader(source)
    for key in KEPT_HEADER:
        if key in original:
            header[key] = original[key]
    fits.HDUList([fits.PrimaryHDU(header=header), fits.BinTableHDU.from_columns(columns)]).writeto(target, overwrite=True)
