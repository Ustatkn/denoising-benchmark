"""Spatial-domain denoising filters (Week 3.2): mean, Gaussian and median.

Every function takes an (H, W, 3) uint8 image and returns a new (H, W, 3) uint8
image. Each RGB channel is filtered on its own (Week 7 s. 32), the window is
`size` x `size` (odd, at least 3), and the image border is handled by mirroring
(SciPy `mode="mirror"` == NumPy `np.pad(..., mode="reflect")`). The input is
never modified: float results are rounded and clipped back to uint8.
"""

import numpy as np
import scipy.ndimage

_SPATIAL_AXES = (0, 1)  # rows and columns; the channel axis (2) is never mixed


def _check_size(size: int) -> None:
    """Raise ValueError unless `size` is an odd window width of at least 3."""
    if size < 3 or size % 2 == 0:
        raise ValueError(f"Filter size must be odd and >= 3, got {size}")


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Round to the nearest integer, clip to [0, 255] and convert to uint8."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def mean_filter(img: np.ndarray, size: int) -> np.ndarray:
    """Box (averaging) filter: every pixel becomes the mean of its size x size window."""
    _check_size(size)
    smoothed = scipy.ndimage.uniform_filter(
        img.astype(np.float64), size=size, axes=_SPATIAL_AXES, mode="mirror"
    )
    return _to_uint8(smoothed)


def gaussian_filter(img: np.ndarray, size: int) -> np.ndarray:
    """Gaussian smoothing with a kernel that is exactly size x size.

    Sigma follows the rule sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8, which gives
    0.8 for size 3 and 1.1 for size 5. (⚠️ builder choice: the slides do not fix
    a size-to-sigma rule.) `truncate` is set so the kernel radius is (size - 1) / 2.
    """
    _check_size(size)
    sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    radius = (size - 1) // 2
    smoothed = scipy.ndimage.gaussian_filter(
        img.astype(np.float64),
        sigma=sigma,
        truncate=radius / sigma,
        axes=_SPATIAL_AXES,
        mode="mirror",
    )
    return _to_uint8(smoothed)


def median_filter(img: np.ndarray, size: int) -> np.ndarray:
    """Median filter, our own implementation: each pixel becomes the median of its window.

    The border is mirrored with `np.pad(mode="reflect")`, every size x size window
    is exposed as a view with `sliding_window_view`, and `np.median` is taken
    over the two window axes, separately for each channel.
    """
    _check_size(size)
    radius = size // 2
    padded = np.pad(img, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size), axis=_SPATIAL_AXES
    )  # shape (H, W, 3, size, size)
    return _to_uint8(np.median(windows, axis=(-2, -1)))
