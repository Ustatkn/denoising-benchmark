"""Noise models from the slides (Week 3.2 s. 49): Gaussian, salt & pepper, speckle, periodic.

Every function takes an (H, W, 3) uint8 image and returns a new (H, W, 3) uint8
image. The input is never modified (it may be read-only): the math is done in
float64 on a copy, then rounded and clipped to [0, 255].
"""

import numpy as np

# Levels per noise kind, mildest to strongest. Dict order is the noise index
# used for seeding: gaussian=0, salt_pepper=1, speckle=2, periodic=3.
NOISE_LEVELS: dict[str, tuple[float, float, float]] = {
    "gaussian": (10, 20, 30),  # sigma, in gray levels
    "salt_pepper": (0.02, 0.05, 0.10),  # fraction of pixels corrupted
    "speckle": (0.1, 0.2, 0.3),  # sigma of the multiplicative factor
    "periodic": (20, 40, 60),  # amplitude, in gray levels
}


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Round to the nearest integer, clip to [0, 255] and convert to uint8."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def add_gaussian(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise: I + N(0, sigma^2), drawn independently per pixel and channel."""
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return _to_uint8(noisy)


def add_salt_pepper(img: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    """Impulse noise: a fraction `amount` of pixels becomes black (0) or white (255).

    All 3 channels of a corrupted pixel are set together, so the impulses are
    black/white and never colored. Salt and pepper are equally likely.
    """
    draw = rng.random(img.shape[:2])  # one uniform number per pixel, shared by the 3 channels
    noisy = img.astype(np.float64)
    noisy[draw < amount / 2] = 0.0  # pepper
    noisy[draw >= 1.0 - amount / 2] = 255.0  # salt
    return _to_uint8(noisy)


def add_speckle(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Multiplicative noise: I * (1 + N(0, sigma^2)), drawn independently per pixel and channel."""
    noisy = img.astype(np.float64) * (1.0 + rng.normal(0.0, sigma, size=img.shape))
    return _to_uint8(noisy)


def add_periodic(
    img: np.ndarray, amplitude: float, cycles: tuple[int, int] = (24, 24)
) -> np.ndarray:
    """Sinusoidal stripe noise: A * sin(2*pi * (cx*x/W + cy*y/H)), same on all channels.

    x is the column and y the row; `cycles = (cx, cy)` are whole cycles across the
    image, so the spectrum peak falls exactly on a DFT bin (no leakage). The
    pattern is deterministic, so no random generator is needed.
    """
    height, width = img.shape[:2]
    cx, cy = cycles
    x = np.arange(width, dtype=np.float64)[np.newaxis, :]
    y = np.arange(height, dtype=np.float64)[:, np.newaxis]
    stripes = amplitude * np.sin(2.0 * np.pi * (cx * x / width + cy * y / height))
    noisy = img.astype(np.float64) + stripes[:, :, np.newaxis]
    return _to_uint8(noisy)


def apply_noise(
    img: np.ndarray, kind: str, level: float, rng: np.random.Generator
) -> np.ndarray:
    """Add noise of the given `kind` (a key of NOISE_LEVELS) at strength `level`.

    `rng` is unused for "periodic", which is deterministic.
    Raises ValueError for an unknown kind.
    """
    if kind == "gaussian":
        return add_gaussian(img, level, rng)
    if kind == "salt_pepper":
        return add_salt_pepper(img, level, rng)
    if kind == "speckle":
        return add_speckle(img, level, rng)
    if kind == "periodic":
        return add_periodic(img, level)
    raise ValueError(f"Unknown noise kind: {kind!r} (expected one of {list(NOISE_LEVELS)})")
