"""Experiment runner: the main benchmark, the error-curve sweep and the CSV writer.

Every (image, noise, level) combination gets one noisy image, generated once with
`np.random.default_rng([seed, image_idx, noise_idx, level_idx])` and shared by all
filters (and by the `noisy` baseline row). `image_idx` is the position in the
sorted image keys, `noise_idx` the position in `noise.NOISE_LEVELS` and
`level_idx` the position in that noise's level tuple. Output order is stable.
"""

import csv
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import numpy as np
import scipy.ndimage

import frequency
import metrics
import noise
import spatial

Row = dict[str, str | int | float]

DEFAULT_SEED = 2026

# The 9 filters of the main experiment, in output order. Settings are fixed in advance
# (none tuned on the data); Butterworth uses order 2.
FILTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "mean_3": partial(spatial.mean_filter, size=3),
    "mean_5": partial(spatial.mean_filter, size=5),
    "gaussian_3": partial(spatial.gaussian_filter, size=3),
    "gaussian_5": partial(spatial.gaussian_filter, size=5),
    "median_3": partial(spatial.median_filter, size=3),
    "median_5": partial(spatial.median_filter, size=5),
    "butterworth_60": partial(frequency.butterworth_lowpass, d0=60, order=2),
    "butterworth_30": partial(frequency.butterworth_lowpass, d0=30, order=2),
    "notch": frequency.notch_reject,
}

# Error-curve sweep: window sizes for the spatial families, cutoffs D0 for Butterworth.
CURVE_SIZES = tuple(range(3, 16, 2))  # 3, 5, ..., 15
CURVE_D0S = tuple(range(10, 251, 10))  # 10, 20, ..., 250
CURVE_FAMILIES: dict[str, tuple[int, ...]] = {
    "mean": CURVE_SIZES,
    "gaussian": CURVE_SIZES,
    "median": CURVE_SIZES,
    "butterworth": CURVE_D0S,
}


def _noisy_image(
    clean: np.ndarray, seed: int, image_idx: int, noise_idx: int, level_idx: int
) -> np.ndarray:
    """The noisy image for one (image, noise, level) cell, with the seeding rule of the module.

    Also used by `figures` so that example figures show exactly the noisy images behind the
    main results.
    """
    kind, levels = list(noise.NOISE_LEVELS.items())[noise_idx]
    rng = np.random.default_rng([seed, image_idx, noise_idx, level_idx])
    return noise.apply_noise(clean, kind, levels[level_idx], rng)


def _noisy_images(
    images: dict[str, np.ndarray], seed: int
) -> Iterator[tuple[str, str, float, np.ndarray, np.ndarray]]:
    """Yield (image name, noise kind, level, clean image, noisy image) in stable order.

    Order: images sorted by key, then NOISE_LEVELS order, then levels. Each noisy
    image is generated exactly once, with the seeding rule from the module docstring.
    """
    if not images:
        raise ValueError("images must contain at least one image")
    for image_idx, name in enumerate(sorted(images)):
        clean = images[name]
        for noise_idx, (kind, levels) in enumerate(noise.NOISE_LEVELS.items()):
            for level_idx, level in enumerate(levels):
                noisy = _noisy_image(clean, seed, image_idx, noise_idx, level_idx)
                yield name, kind, level, clean, noisy


def run_main(images: dict[str, np.ndarray], seed: int = DEFAULT_SEED) -> list[Row]:
    """Run the main experiment and return one row per (image, noise, level, filter).

    Keys: image, noise, level, filter, psnr, ssim. `level` is the real level value
    (e.g. 10 or 0.05). For each noisy image the `noisy` baseline row (the noisy
    image itself compared with the clean one) comes first, then the 9 FILTERS in
    order. With 8 images that is 8 x 4 x 3 x 10 = 960 rows.
    """
    rows: list[Row] = []
    for name, kind, level, clean, noisy in _noisy_images(images, seed):
        candidates = {"noisy": noisy}
        candidates.update({label: apply(noisy) for label, apply in FILTERS.items()})
        for label, result in candidates.items():
            rows.append(
                {
                    "image": name,
                    "noise": kind,
                    "level": level,
                    "filter": label,
                    "psnr": metrics.psnr(clean, result),
                    "ssim": metrics.ssim(clean, result),
                }
            )
    return rows


def _curve_filter(family: str, param: int) -> Callable[[np.ndarray], np.ndarray]:
    """Return the filter for one error-curve point (`param` is a window size or D0)."""
    if family == "mean":
        return partial(spatial.mean_filter, size=param)
    if family == "gaussian":
        return partial(spatial.gaussian_filter, size=param)
    if family == "median":
        # scipy is used here for speed: sizes up to 15 make our own sliding-window median
        # very slow. Task 3 showed it is identical to spatial.median_filter (same mirror
        # border, per-channel window (k, k, 1)).
        return partial(scipy.ndimage.median_filter, size=(param, param, 1), mode="mirror")
    if family == "butterworth":
        return partial(frequency.butterworth_lowpass, d0=param, order=2)
    raise ValueError(f"Unknown filter family: {family!r} (expected one of {list(CURVE_FAMILIES)})")


def run_error_curve(images: dict[str, np.ndarray], seed: int = DEFAULT_SEED) -> list[Row]:
    """Sweep filter strength and return the MSE averaged over all images.

    Keys: noise, level, family, param, mse. Families: mean, gaussian, median (sizes
    3, 5, ..., 15) and butterworth (D0 = 10, 20, ..., 250). The noisy images are the
    same as in `run_main` (same seeding). Rows are ordered by noise, level, family
    (mean, gaussian, median, butterworth) and param; with 4 x 3 x (3 x 7 + 25) = 552
    rows in total. The `median` family uses scipy.ndimage.median_filter for speed
    (identical output to our own median, see `_curve_filter`).
    """
    totals: dict[tuple[str, float, str, int], float] = {
        (kind, level, family, param): 0.0
        for kind, levels in noise.NOISE_LEVELS.items()
        for level in levels
        for family, params in CURVE_FAMILIES.items()
        for param in params
    }
    filters = {
        (family, param): _curve_filter(family, param)
        for family, params in CURVE_FAMILIES.items()
        for param in params
    }
    for _, kind, level, clean, noisy in _noisy_images(images, seed):
        for (family, param), apply in filters.items():
            totals[(kind, level, family, param)] += metrics.mse(clean, apply(noisy))

    n_images = len(images)
    return [
        {"noise": kind, "level": level, "family": family, "param": param, "mse": total / n_images}
        for (kind, level, family, param), total in totals.items()
    ]


def write_csv(rows: list[Row], path: Path) -> None:
    """Write rows to a CSV file; the header is the key order of the first row.

    Creates missing parent directories. Raises ValueError for an empty list
    (there would be no header to write).
    """
    if not rows:
        raise ValueError("Cannot write a CSV file without rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
