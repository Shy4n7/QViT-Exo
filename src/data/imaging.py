"""Light-curve to image transforms for the exoplanet transit vetting pipeline.

Two transforms are provided:
- Recurrence Plot (RP): encodes temporal recurrence structure as a distance matrix.
- Gramian Angular Difference Field (GADF): encodes temporal correlations in polar coordinates.

Both operate on 1D flux arrays and return (size, size) float32 images.
``generate_image_pair`` stacks both into a (2, size, size) tensor ready for a
2-channel CNN / Vision Transformer input.

All functions are pure (no mutation of inputs).
"""

from __future__ import annotations

import numpy as np
from pyts.image import GramianAngularField
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resample(flux: np.ndarray, target_size: int) -> np.ndarray:
    """Resample a 1D array to *target_size* points without mutating it.

    Shrinking averages the points in each bin, so a narrow transit is diluted
    but never skipped. Stretching interpolates linearly.
    """
    n = len(flux)
    if n == target_size:
        return flux.copy()
    if n > target_size:
        return np.array([part.mean() for part in np.array_split(np.asarray(flux, float), target_size)])
    x_original = np.linspace(0.0, 1.0, n)
    return interp1d(x_original, flux, kind="linear", assume_sorted=True)(np.linspace(0.0, 1.0, target_size))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_recurrence_plot(flux: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert a 1D flux array to a Recurrence Plot distance image.

    Steps
    -----
    1. Resample *flux* to *size* points.
    2. Take the absolute difference between every pair of points.
    3. Divide by the largest difference, so values lie in [0, 1] and the main
       diagonal is 0. No threshold: thresholding threw away transit depth.
    4. Cast to float32.

    Parameters
    ----------
    flux:
        1D array of flux values.
    size:
        Target image dimension; output shape is (size, size).

    Returns
    -------
    np.ndarray
        Shape (size, size), dtype float32, values in [0.0, 1.0].
        Main diagonal is 0.0 (zero self-distance).
    """
    resampled = _resample(flux, size)
    distance = np.abs(resampled[:, None] - resampled[None, :])
    largest = distance.max()
    return (distance / largest if largest > 0 else distance).astype(np.float32)


def compute_gadf(flux: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert a 1D flux array to a Gramian Angular Difference Field image.

    Steps
    -----
    1. Resample *flux* to *size* points.
    2. Apply ``pyts.image.GramianAngularField(method='difference', image_size=size)``.
    3. Clip to [-1.0, 1.0] to guard against floating-point overshoot.
    4. Cast to float32.

    Parameters
    ----------
    flux:
        1D array of flux values.
    size:
        Target image dimension; output shape is (size, size).

    Returns
    -------
    np.ndarray
        Shape (size, size), dtype float32, values in [-1.0, 1.0].
    """
    resampled = _resample(flux, size)
    x = resampled.reshape(1, -1)

    transformer = GramianAngularField(method="difference", image_size=size)
    gadf = transformer.fit_transform(x)[0]  # shape (size, size), float64

    clipped = np.clip(gadf, -1.0, 1.0)
    return clipped.astype(np.float32)


def generate_image_pair(flux: np.ndarray, size: int = 64) -> np.ndarray:
    """Generate a 2-channel image from a 1D flux array.

    Channel 0: Recurrence Plot (via ``compute_recurrence_plot``).
    Channel 1: Gramian Angular Difference Field (via ``compute_gadf``).

    Parameters
    ----------
    flux:
        1D array of flux values.
    size:
        Target spatial dimension; output shape is (2, size, size).

    Returns
    -------
    np.ndarray
        Shape (2, size, size), dtype float32.
    """
    rp = compute_recurrence_plot(flux, size=size)
    gadf = compute_gadf(flux, size=size)
    return np.stack([rp, gadf], axis=0)
