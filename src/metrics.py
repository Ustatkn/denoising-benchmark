"""Image quality metrics from the slides (Week 6 s. 4-6): MSE, PSNR and SSIM.

All functions compare a reference image with a test image of the same shape
(here (H, W, 3) uint8) and return a Python float. Inputs are never modified.
"""

import math

import numpy as np
from skimage.metrics import structural_similarity


def _check_same_shape(ref: np.ndarray, test: np.ndarray) -> None:
    if ref.shape != test.shape:
        raise ValueError(f"Images must have the same shape, got {ref.shape} and {test.shape}")


def mse(ref: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error over all pixels and channels (Week 6 s. 5).

    Computed in float64, so uint8 subtraction never wraps around.
    """
    _check_same_shape(ref, test)
    diff = ref.astype(np.float64) - test.astype(np.float64)
    return float(np.mean(diff**2))


def psnr(ref: np.ndarray, test: np.ndarray, max_value: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB: 10 * log10(MAX^2 / MSE) (Week 6 s. 5).

    Returns math.inf when the images are identical (MSE = 0).
    """
    error = mse(ref, test)
    if error == 0.0:
        return math.inf
    return float(10.0 * math.log10(max_value**2 / error))


def ssim(ref: np.ndarray, test: np.ndarray) -> float:
    """Structural similarity (Week 6 s. 6), averaged over the 3 color channels.

    Uses scikit-image with data_range=255 (8-bit images). 1.0 means identical.
    """
    _check_same_shape(ref, test)
    return float(structural_similarity(ref, test, data_range=255, channel_axis=-1))
