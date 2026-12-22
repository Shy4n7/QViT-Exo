"""Which star does the dip come from? Difference-image test on TESS pixels.

Subtracting the in-transit image from the image just before and after leaves a
star-shaped spot where the light went missing. If that spot is not on the
target, a neighbour is dimming (usually an eclipsing binary).
"""
from __future__ import annotations

import logging
import time as clock
import warnings

import numpy as np

from . import cloud_pixels

log = logging.getLogger(__name__)

UNCLEAR = {"verdict": "unclear", "offset": None, "detection": 0.0, "preference": 0.0}
CUTOUT = 15             # pixels, 21 arcsec each
PSF_SIGMA = 0.85        # pixels
GRID = np.arange(1.0, CUTOUT - 2 + 0.05, 0.1)
MIN_DETECTION = 25.0    # chi-square gain of a spot over no spot
MIN_PREFERENCE = 25.0   # chi-square gain of the best place over the target's place
MIN_OFFSET = 1.0        # pixels; the star shape is only approximate below this
N_NULL = 30
ATTEMPTS = 3


def _difference(time, cube, period, t0, duration, blocked=None):
    """Median over transits of (just outside - inside) per pixel, so one eclipse of another star cannot win."""
    number = np.round((time - t0) / period)
    dt = np.abs(time - t0 - number * period)
    free = np.ones(len(time), bool) if blocked is None else ~blocked
    inside, outside = free & (dt < 0.4 * duration), free & (dt > 0.75 * duration) & (dt < 1.75 * duration)
    events = [cube[outside & (number == n)].mean(0) - cube[inside & (number == n)].mean(0)
              for n in np.unique(number[inside]) if (outside & (number == n)).any()]
    return np.median(events, axis=0) if events else None


def _spot_fits(image, noise):
    """Best spot brightness at every grid place, and how much it improves chi-square."""
    ys, xs = np.mgrid[:image.shape[0], :image.shape[1]]
    w = 1 / noise.ravel() ** 2
    gx = np.exp(-0.5 * ((GRID[:, None] - xs[0]) / PSF_SIGMA) ** 2)
    spots = np.einsum("iy,jx->ijyx", gx, gx).reshape(len(GRID) ** 2, -1)
    spots = spots - (spots @ w / w.sum())[:, None]  # a flat background is always allowed
    d = image.ravel() - image.ravel() @ w / w.sum()
    dot, norm = spots @ (w * d), (spots ** 2) @ w
    return np.where(dot > 0, dot ** 2 / norm, 0.0).reshape(len(GRID), len(GRID))


def difference_images(time, cube, period, t0, duration):
    """(difference image, its noise, the same at other times, average image), or None if the data cannot tell."""
    ok = np.isfinite(time) & np.isfinite(cube).all(axis=(1, 2))
    time, cube = time[ok], cube[ok]
    if len(time) < 100:
        return None
    faint = np.median(cube, axis=0) <= np.percentile(np.median(cube, axis=0), 20)
    cube = cube - np.median(cube[:, faint], axis=1)[:, None, None]
    image = _difference(time, cube, period, t0, duration)
    in_transit = np.abs((time - t0 + period / 2) % period - period / 2) < 0.75 * duration
    shifts = np.linspace(1.5 * duration, period - 1.5 * duration, N_NULL)
    nulls = [n for n in (_difference(time, cube, period, t0 + s, duration, in_transit) for s in shifts) if n is not None]
    if image is None or len(nulls) < 5:
        return None
    noise = 1.4826 * np.median(np.abs(nulls - np.median(nulls, axis=0)), axis=0)
    noise = np.maximum(noise, 0.5 * np.median(noise))
    return (image, noise, nulls, np.median(cube, axis=0)) if (noise > 0).all() else None


def locate(time, cube, target_xy, period, t0, duration) -> dict:
    """verdict is on_target, off_target or unclear; offset in pixels."""
    return judge(difference_images(time, cube, period, t0, duration), target_xy)


def judge(images, target_xy) -> dict:
    if images is None:
        return dict(UNCLEAR)
    image, noise, nulls, _ = images
    gain = _spot_fits(image, noise)
    row, col = np.unravel_index(np.argmax(gain), gain.shape)
    tx, ty = target_xy
    at_target = gain[np.argmin(np.abs(GRID - ty)), np.argmin(np.abs(GRID - tx))]
    offset = float(np.hypot(GRID[col] - tx, GRID[row] - ty))
    detection, preference = float(gain[row, col]), float(gain[row, col] - at_target)
    at_other_times = max(_spot_fits(sign * null, noise)[row, col] for null in nulls for sign in (1, -1))
    if detection < MIN_DETECTION:
        verdict = "unclear"
    elif offset <= MIN_OFFSET:
        verdict = "on_target"
    else:
        verdict = "off_target" if preference >= MIN_PREFERENCE and detection > at_other_times else "unclear"
    return {"verdict": verdict, "offset": round(offset, 2), "detection": round(detection, 1), "preference": round(preference, 1)}


def fetch_cutout(ra, dec, sector):
    """(time, cube, target pixel) from the full-frame images."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    from astroquery.mast import Tesscut

    where = SkyCoord(ra * u.deg, dec * u.deg)
    for attempt in range(ATTEMPTS):
        try:
            found = Tesscut.get_cutouts(coordinates=where, size=CUTOUT, sector=int(sector))
            break
        except Exception as e:
            log.warning("cutout failed: %s", e)
            if attempt == ATTEMPTS - 1:
                raise
            clock.sleep(5 * (attempt + 1))
    if not found:
        raise LookupError(f"no pixels for sector {sector}")
    with found[0] as h, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = h[1].data
        good = data["QUALITY"] == 0
        x, y = WCS(h[2].header).world_to_pixel(where)
        return (np.asarray(data["TIME"], float)[good], np.asarray(data["FLUX"], float)[good], (float(x), float(y)))


def star_pixels(star):
    """From the cloud copy when the camera is known, because it is much faster; otherwise from TESScut."""
    if star.get("camera") and star.get("ccd"):
        try:
            return cloud_pixels.fetch_cutout(star["ra"], star["dec"], star["sector"], star["camera"], star["ccd"], CUTOUT)
        except LookupError as e:
            log.warning("not in the cloud copy: %s", e)
    return fetch_cutout(star["ra"], star["dec"], star["sector"])


def pixel_check(star, period, t0, duration) -> dict:
    return pixel_check_with_images(star, period, t0, duration)[0]


def pixel_check_with_images(star, period, t0, duration) -> tuple[dict, dict | None]:
    """The verdict, and the images for tess_hunt.image_model (None if there are none)."""
    try:
        time, cube, target = star_pixels(star)
    except Exception as e:
        return {**UNCLEAR, "error": str(e)[:120]}, None
    images = difference_images(time, cube, period, t0, duration)
    if images is None:
        return dict(UNCLEAR), None
    difference, noise, _, average = images
    return judge(images, target), {"difference": difference, "noise": noise, "average": average, "target": target}
