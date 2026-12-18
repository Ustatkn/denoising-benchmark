"""Frequency-domain denoising filters: Butterworth lowpass and our own notch reject.

Every function takes an (H, W, 3) uint8 image and returns a new (H, W, 3) uint8
image. Each RGB channel is filtered on its own (Week 7 s. 32): FFT, multiply by
the transfer function H(u, v) in the `fftshift`-ed (centered) layout, inverse
FFT, keep the real part, then round and clip back to uint8. The input is never
modified.
"""

import numpy as np
import scipy.ndimage

_BACKGROUND_SIZE = 15  # median window that estimates the smooth spectrum background
_PEAK_WINDOW = 5  # a peak must be the maximum of its 5 x 5 neighborhood
_NOTCH_ORDER = 2


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Round to the nearest integer, clip to [0, 255] and convert to uint8."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _center_offsets(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Row and column offsets of every frequency bin from the fftshift center (H//2, W//2).

    Returned as broadcastable (H, 1) and (1, W) arrays.
    """
    height, width = shape
    rows = np.arange(height, dtype=np.float64)[:, np.newaxis] - height // 2
    cols = np.arange(width, dtype=np.float64)[np.newaxis, :] - width // 2
    return rows, cols


def _apply_transfer(img: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    """Filter each channel with a centered transfer function and return a uint8 image."""
    out = np.empty(img.shape, dtype=np.float64)
    for channel in range(img.shape[2]):
        spectrum = np.fft.fftshift(np.fft.fft2(img[:, :, channel].astype(np.float64)))
        filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * transfer))
        out[:, :, channel] = filtered.real
    return _to_uint8(out)


def butterworth_lowpass(img: np.ndarray, d0: float, order: int = 2) -> np.ndarray:
    """Butterworth lowpass: H = 1 / (1 + (D / D0)^(2n)).

    D is the distance of each frequency bin from the fftshift center; `d0` is the
    cutoff distance and `order` is n.
    """
    if d0 <= 0:
        raise ValueError(f"Cutoff d0 must be positive, got {d0}")
    if order < 1:
        raise ValueError(f"Order must be >= 1, got {order}")
    rows, cols = _center_offsets(img.shape[:2])
    distance = np.hypot(rows, cols)
    transfer = 1.0 / (1.0 + (distance / d0) ** (2 * order))
    return _apply_transfer(img, transfer)


def _log_spectrum(img: np.ndarray) -> np.ndarray:
    """log1p of the centered magnitude spectrum, mean removed per channel, averaged over channels."""
    channels = []
    for channel in range(img.shape[2]):
        values = img[:, :, channel].astype(np.float64)
        magnitude = np.abs(np.fft.fftshift(np.fft.fft2(values - values.mean())))
        channels.append(np.log1p(magnitude))
    return np.mean(channels, axis=0)


def find_spectral_peaks(
    img: np.ndarray, min_radius: int = 10, threshold: float = 3.0
) -> list[tuple[int, int]]:
    """Find isolated spikes in the spectrum, as (row, col) offsets from the center.

    A bin is a peak when its log spectrum S rises more than `threshold` above the
    local background (median of S over a 15 x 15 window), it lies farther than
    `min_radius` from the center (so the image's own low frequencies are kept),
    and it is the maximum of its 5 x 5 neighborhood. Both symmetric partners of a
    real periodic pattern are returned. Returns [] when there are no peaks.
    """
    log_spectrum = _log_spectrum(img)
    background = scipy.ndimage.median_filter(log_spectrum, size=_BACKGROUND_SIZE, mode="mirror")
    local_max = scipy.ndimage.maximum_filter(log_spectrum, size=_PEAK_WINDOW, mode="mirror")
    rows, cols = _center_offsets(img.shape[:2])

    is_peak = (
        (log_spectrum - background > threshold)
        & (np.hypot(rows, cols) > min_radius)
        & (log_spectrum == local_max)
    )
    height, width = img.shape[:2]
    peak_rows, peak_cols = np.nonzero(is_peak)
    return [
        (int(r) - height // 2, int(c) - width // 2) for r, c in zip(peak_rows, peak_cols)
    ]


def notch_reject(img: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Butterworth notch reject (order 2) over the peaks from `find_spectral_peaks`.

    H = prod_k 1 / (1 + (radius / D_k)^4), where D_k is the distance from peak k.
    Returns the input unchanged (as a copy) when no peaks are found.
    """
    if radius <= 0:
        raise ValueError(f"Notch radius must be positive, got {radius}")
    peaks = find_spectral_peaks(img)
    if not peaks:
        return img.copy()

    rows, cols = _center_offsets(img.shape[:2])
    transfer = np.ones(img.shape[:2], dtype=np.float64)
    power = 2 * _NOTCH_ORDER
    for peak_row, peak_col in peaks:
        distance_pow = np.hypot(rows - peak_row, cols - peak_col) ** power
        # 1 / (1 + (r / D)^4) rewritten as D^4 / (D^4 + r^4): equals 0 at the peak, no division by zero.
        transfer *= distance_pow / (distance_pow + radius**power)
    return _apply_transfer(img, transfer)
