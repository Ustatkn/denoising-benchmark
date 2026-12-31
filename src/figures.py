"""Presentation-ready figures (PNG) from the experiment rows and one example image.

Two groups of functions:

* `plot_heatmaps` and `plot_error_curves` take the rows of `experiment.run_main` and
  `experiment.run_error_curve` (averages over all images).
* The other functions take one example image (an (H, W, 3) uint8 array) and show what the
  filters do to it at the *middle* noise level (index 1 of each `noise.NOISE_LEVELS` entry).

Seeding of the example figures: the noisy images come from `experiment.noisy_image`, i.e.
`np.random.default_rng([seed, image_idx, noise_idx, 1])` (level_idx 1 = middle level), the
same rule as the main experiment. Pass `image_idx` = the example's position in the sorted
dataset (keyword argument, default 0) and the figures show exactly the noisy images behind
that photo's rows in the main results, so the PSNR / SSIM in the titles match those rows.

Every function writes into `out_dir` (created if missing) and returns the written paths.
Figures are saved at 150 dpi, the photo-heavy ones (grids, difference images) at 100 dpi so
that every PNG stays under 2 MB. Inputs are never modified; every figure is closed after
saving.
"""

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only: no GUI, safe on machines without a display

import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import experiment  # noqa: E402
import frequency  # noqa: E402
import metrics  # noqa: E402
import noise  # noqa: E402

Row = experiment.Row

DPI = 150
PHOTO_DPI = 100  # grids and difference images: noisy photos barely compress, keep files < 2 MB
MIDDLE_LEVEL = 1  # level index used by the example-image figures

_INK = "#191919"  # text
_INK_SOFT = "#666666"  # secondary text, ticks
_GRID = "#e6e6e6"
_RING = "#f47230"  # highlight color for circled spikes

# One consistent size scale, all >= 11 pt (readable when the PNG is shrunk onto a slide).
_STYLE = {
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
    "text.color": _INK,
    "axes.labelcolor": _INK,
    "axes.edgecolor": _INK_SOFT,
    "xtick.color": _INK_SOFT,
    "ytick.color": _INK_SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": _GRID,
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}

# Line colors per filter family: slots 1-3 of a validated categorical palette (they appear
# together in one axes) and violet for Butterworth (always alone in its own axes).
_FAMILY_STYLE = {
    "mean": ("#257de0", "o"),
    "gaussian": ("#f47230", "s"),
    "median": ("#00b894", "^"),
    "butterworth": ("#6a4ce2", "D"),
}
_CHANNEL_COLORS = {"R": "#e03131", "G": "#2f9e44", "B": "#1c7ed6"}  # semantic, not a series palette

_NOISE_NAMES = {
    "gaussian": "Gaussian noise",
    "salt_pepper": "Salt & pepper noise",
    "speckle": "Speckle noise",
    "periodic": "Periodic noise",
}
_LEVEL_NAMES = {
    "gaussian": "σ",
    "salt_pepper": "amount",
    "speckle": "σ",
    "periodic": "amplitude",
}
_LEVEL_AXIS_LABELS = {
    "gaussian": "Gaussian σ (gray levels)",
    "salt_pepper": "Fraction of corrupted pixels",
    "speckle": "Speckle σ (multiplicative)",
    "periodic": "Stripe amplitude (gray levels)",
}
_METRICS = {
    "psnr": ("PSNR", "PSNR (dB), higher = better", 2),
    "ssim": ("SSIM", "SSIM, higher = better", 3),
}  # key -> (short name, colorbar label, annotation decimals)

_HEATMAP_CMAP = plt.colormaps["viridis"].with_extremes(bad="#d9d9d9")


# --------------------------------------------------------------------------- helpers


@dataclass(frozen=True)
class _FilterResult:
    """One filter applied to one noisy image, with its scores against the clean image."""

    image: np.ndarray
    psnr: float
    ssim: float


@contextmanager
def _canvas(
    path: Path,
    nrows: int,
    ncols: int,
    figsize: tuple[float, float],
    *,
    sharey: bool | str = False,
    dpi: int = DPI,
) -> Iterator[tuple[Figure, np.ndarray]]:
    """Create a figure with the shared style, save it to `path` on success, always close it."""
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=figsize, squeeze=False, sharey=sharey, layout="constrained"
        )
        try:
            yield fig, axes
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=dpi)
        finally:
            plt.close(fig)


def _check_example(example: np.ndarray) -> None:
    if example.ndim != 3 or example.shape[2] != 3 or example.dtype != np.uint8:
        raise ValueError(
            f"example must be an (H, W, 3) uint8 image, got shape {example.shape}, "
            f"dtype {example.dtype}"
        )


def _noise_title(kind: str, level: float | None = None) -> str:
    if level is None:
        return _NOISE_NAMES[kind]
    return f"{_NOISE_NAMES[kind]} ({_LEVEL_NAMES[kind]} = {level:g})"


def _score_text(psnr: float, ssim: float) -> str:
    return f"{psnr:.2f} dB / {ssim:.3f}"


def _kinds_present(rows: Sequence[Row]) -> list[str]:
    """Noise kinds that occur in `rows`, in NOISE_LEVELS order."""
    present = {row["noise"] for row in rows}
    return [kind for kind in noise.NOISE_LEVELS if kind in present]


def _middle_noisy(
    example: np.ndarray, seed: int, image_idx: int = 0
) -> dict[str, np.ndarray]:
    """Noisy copy of `example` per noise kind at the middle level (see module docstring)."""
    _check_example(example)
    if image_idx < 0:
        raise ValueError(f"image_idx must be >= 0, got {image_idx}")
    return {
        kind: experiment.noisy_image(example, seed, image_idx, noise_idx, MIDDLE_LEVEL)
        for noise_idx, kind in enumerate(noise.NOISE_LEVELS)
    }


def _apply_filters(original: np.ndarray, noisy: np.ndarray) -> dict[str, _FilterResult]:
    """Apply the 9 experiment filters to `noisy` (FILTERS order) and score each result."""
    results = {}
    for name, apply in experiment.FILTERS.items():
        out = apply(noisy)
        results[name] = _FilterResult(out, metrics.psnr(original, out), metrics.ssim(original, out))
    return results


def _rank_filters(results: dict[str, _FilterResult]) -> list[tuple[str, _FilterResult]]:
    """Filters sorted by PSNR, best first (ties keep FILTERS order)."""
    return sorted(results.items(), key=lambda item: item[1].psnr, reverse=True)


def _show(ax: Axes, image: np.ndarray, title: str, *, interpolation: str = "antialiased") -> None:
    ax.imshow(image, interpolation=interpolation)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def scale_to_full_range(values: np.ndarray) -> np.ndarray:
    """Scale to 0..255 for display (Week 2 s. 41): f_m = f - min(f), f_s = 255 * f_m / max(f_m).

    A constant input (max(f_m) = 0) gives an all-black image instead of dividing by zero.
    """
    shifted = values.astype(np.float64) - values.min()
    peak = shifted.max()
    if peak == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.rint(255.0 * shifted / peak).astype(np.uint8)


# --------------------------------------------------------------------------- heatmaps


def _mean_matrix(
    rows: Sequence[Row], kind: str, metric: str
) -> tuple[list[str], list[float], np.ndarray]:
    """Mean of `metric` over images for one noise kind.

    Returns (filters in first-appearance order, levels ascending, matrix[filter, level]).
    Non-finite values (PSNR is math.inf for identical images) are treated as NaN, i.e.
    left out of the average; a cell with no finite value stays NaN.
    """
    kind_rows = [row for row in rows if row["noise"] == kind]
    filters = list(dict.fromkeys(str(row["filter"]) for row in kind_rows))
    levels = sorted({float(row["level"]) for row in kind_rows})
    cells: dict[tuple[str, float], list[float]] = defaultdict(list)
    for row in kind_rows:
        value = float(row[metric])
        if math.isfinite(value):
            cells[(str(row["filter"]), float(row["level"]))].append(value)

    matrix = np.full((len(filters), len(levels)), np.nan)
    for i, name in enumerate(filters):
        for j, level in enumerate(levels):
            values = cells.get((name, level))
            if values:
                matrix[i, j] = float(np.mean(values))
    return filters, levels, matrix


def _highlighted_rows(filters: Sequence[str], matrix: np.ndarray) -> list[int]:
    """Row index of the best (highest) cell per column, or -1 for a column without data.

    All rows compete, the `noisy` baseline included, and a tie goes to `noisy`: when no filter
    beats the noisy image (e.g. `notch` returns it unchanged), the baseline is highlighted.
    Among tied filters the first row wins. NaN cells are ignored.
    """
    best_rows = []
    for column in matrix.T:
        if not np.isfinite(column).any():
            best_rows.append(-1)
            continue
        tied = [i for i, value in enumerate(column) if value == np.nanmax(column)]
        noisy = [i for i in tied if filters[i] == "noisy"]
        best_rows.append(noisy[0] if noisy else tied[0])
    return best_rows


def _plot_heatmap(rows: Sequence[Row], kind: str, metric: str, path: Path) -> None:
    short_name, bar_label, decimals = _METRICS[metric]
    filters, levels, matrix = _mean_matrix(rows, kind, metric)

    finite = matrix[np.isfinite(matrix)]
    low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    norm = Normalize(vmin=low, vmax=high if high > low else low + 1.0)

    with _canvas(path, 1, 1, (7.8, 0.5 * len(filters) + 2.4)) as (fig, axes):
        ax = axes[0, 0]
        image = ax.imshow(np.ma.masked_invalid(matrix), cmap=_HEATMAP_CMAP, norm=norm, aspect="auto")
        ax.set_xticks(range(len(levels)), labels=[f"{level:g}" for level in levels])
        ax.set_yticks(range(len(filters)), labels=filters)
        ax.set_xlabel(_LEVEL_AXIS_LABELS[kind])
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if filters[0] == "noisy":  # separate the baseline row from the filters
            ax.axhline(0.5, color="white", linewidth=4)

        # The best cell of each column is printed in bold (`noisy` wins ties, see helper).
        best_rows = _highlighted_rows(filters, matrix)
        for j, best in enumerate(best_rows):
            for i in range(len(filters)):
                value = matrix[i, j]
                if np.isnan(value):
                    text, color = "n/a", _INK
                else:
                    red, green, blue, _ = _HEATMAP_CMAP(norm(value))
                    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                    text, color = f"{value:.{decimals}f}", "black" if luminance > 0.5 else "white"
                ax.text(
                    j, i, text, ha="center", va="center", color=color, fontsize=11,
                    fontweight="bold" if i == best else "normal",
                )  # fmt: skip

        fig.colorbar(image, ax=ax, label=bar_label)
        ax.set_title(f"{_noise_title(kind)}: mean {short_name} over images")


def plot_heatmaps(main_rows: Sequence[Row], out_dir: Path) -> list[Path]:
    """Write `heatmap_{psnr|ssim}_{noise}.png`: filters (rows) x noise levels (columns).

    Each cell is the mean over images, annotated with 2 decimals (PSNR) or 3 (SSIM).
    Infinite PSNR values (identical images) are left out of the average (treated as NaN).
    The colormap is viridis (perceptually uniform); brighter always means better.
    The best cell per column is bold; the `noisy` row competes too and wins ties.
    """
    if not main_rows:
        raise ValueError("main_rows is empty: nothing to plot")
    out_dir = Path(out_dir)
    written = []
    for metric in _METRICS:
        for kind in _kinds_present(main_rows):
            path = out_dir / f"heatmap_{metric}_{kind}.png"
            _plot_heatmap(main_rows, kind, metric, path)
            written.append(path)
    return written


# --------------------------------------------------------------------------- error curves


def _plot_family(ax: Axes, family: str, family_rows: Sequence[Row], rank: int) -> None:
    """Draw one MSE-vs-parameter curve and mark its minimum (W5 s. 54: "min at ...").

    `rank` is the curve's position in its axes: later curves get smaller stars drawn on top,
    so stars that sit on the same point (equal minima) stay visible.
    """
    color, marker = _FAMILY_STYLE[family]
    ordered = sorted(family_rows, key=lambda row: float(row["param"]))
    params = [int(row["param"]) for row in ordered]
    errors = [float(row["mse"]) for row in ordered]
    best = int(np.argmin(errors))
    if family == "butterworth":
        label = f"{family} (min at D0 = {params[best]})"
    else:
        label = f"{family} (min at {params[best]}×{params[best]})"
    ax.plot(params, errors, color=color, marker=marker, markersize=5, linewidth=1.8, label=label)
    ax.plot(
        params[best], errors[best], linestyle="none", marker="*", markersize=20 - 4 * rank,
        color=color, markeredgecolor=_INK, markeredgewidth=1.0, zorder=5 + rank,
    )  # fmt: skip


def _plot_error_curve(rows: Sequence[Row], kind: str, path: Path) -> None:
    kind_rows = [row for row in rows if row["noise"] == kind]
    levels = sorted({float(row["level"]) for row in kind_rows})
    families = list(dict.fromkeys(str(row["family"]) for row in kind_rows))
    # Window sizes (3..15) and cutoffs D0 (10..250) live on different axes: one row each.
    groups = [
        ("Window size (pixels)", [f for f in families if f != "butterworth"]),
        ("Butterworth cutoff D0", [f for f in families if f == "butterworth"]),
    ]
    groups = [(label, members) for label, members in groups if members]

    with _canvas(
        path, len(groups), len(levels), (4.8 * len(levels), 3.9 * len(groups) + 0.8), sharey="col"
    ) as (fig, axes):
        for i, (x_label, members) in enumerate(groups):
            for j, level in enumerate(levels):
                ax = axes[i, j]
                for rank, family in enumerate(members):
                    family_rows = [
                        row
                        for row in kind_rows
                        if row["family"] == family and float(row["level"]) == level
                    ]
                    _plot_family(ax, family, family_rows, rank)
                ax.set_xlabel(x_label)
                ax.legend(loc="upper center", frameon=False)
                if i == 0:
                    ax.set_title(f"{_LEVEL_NAMES[kind]} = {level:g}")
                if j == 0:
                    ax.set_ylabel("MSE (mean over images)")
                params = sorted({int(row["param"]) for row in kind_rows if row["family"] in members})
                if members == ["butterworth"]:
                    ax.set_xticks([d0 for d0 in params if d0 % 50 == 0])  # 50, 100, ... (no crowding)
                else:
                    ax.set_xticks(params)  # the real odd window sizes 3, 5, ..., 15
        for j in range(len(levels)):
            # Rows share the y axis per column; start at 0 (an MSE is never negative) and leave
            # headroom for the legends.
            top = max(ax.dataLim.y1 for ax in axes[:, j])
            axes[0, j].set_ylim(0, 1.25 * top)
        fig.suptitle(f"{_noise_title(kind)}: error vs filter strength (★ = minimum)")


def plot_error_curves(curve_rows: Sequence[Row], out_dir: Path) -> list[Path]:
    """Write `error_curve_{noise}.png`: MSE against filter strength, one column per level.

    The top row shows the spatial filters against window size, the bottom row Butterworth
    against the cutoff D0 (different x scales); the minimum of every curve is starred and
    named in the legend ("min at ...", W5 s. 54).
    """
    if not curve_rows:
        raise ValueError("curve_rows is empty: nothing to plot")
    out_dir = Path(out_dir)
    written = []
    for kind in _kinds_present(curve_rows):
        path = out_dir / f"error_curve_{kind}.png"
        _plot_error_curve(curve_rows, kind, path)
        written.append(path)
    return written


# --------------------------------------------------------------------------- example figures


def _grid_panels(example: np.ndarray, noisy: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """(title, image) of the grid: original, noisy and the 9 filters, scores in the titles."""
    panels = [("original", example)]
    noisy_scores = _score_text(metrics.psnr(example, noisy), metrics.ssim(example, noisy))
    panels.append((f"noisy\n{noisy_scores}", noisy))
    for name, result in _apply_filters(example, noisy).items():
        panels.append((f"{name}\n{_score_text(result.psnr, result.ssim)}", result.image))
    return panels


def plot_comparison_grid(
    example: np.ndarray,
    out_dir: Path,
    seed: int = experiment.DEFAULT_SEED,
    *,
    image_idx: int = 0,
) -> list[Path]:
    """Write `grid_{noise}.png`: original, noisy and the 9 filters at the middle level.

    Every panel but the original is titled with its PSNR / SSIM against the original.
    `image_idx` selects the noise realization (module docstring).
    """
    _check_example(example)
    out_dir = Path(out_dir)
    height, width = example.shape[:2]
    # 11 panels: portrait images use 2 wide rows, landscape images 3 rows of 4.
    ncols = 6 if height > width else 4
    nrows = math.ceil((2 + len(experiment.FILTERS)) / ncols)
    panel_width = 2.2
    panel_height = panel_width * height / width + 0.5  # room for the 2-line title

    written = []
    for kind, noisy in _middle_noisy(example, seed, image_idx).items():
        level = noise.NOISE_LEVELS[kind][MIDDLE_LEVEL]
        panels = _grid_panels(example, noisy)

        path = out_dir / f"grid_{kind}.png"
        figsize = (panel_width * ncols, panel_height * nrows + 0.7)
        with _canvas(path, nrows, ncols, figsize, dpi=PHOTO_DPI) as (fig, axes):
            for ax, (title, image) in zip(axes.flat, panels):
                _show(ax, image, title)
            for ax in list(axes.flat)[len(panels) :]:
                ax.set_visible(False)
            fig.suptitle(f"{_noise_title(kind, level)}: PSNR / SSIM against the original")
        written.append(path)
    return written


def plot_difference_images(
    example: np.ndarray,
    out_dir: Path,
    seed: int = experiment.DEFAULT_SEED,
    *,
    image_idx: int = 0,
) -> list[Path]:
    """Write `diff_{noise}.png`: original, best filter output and |original - best filter|.

    "Best" is the filter with the highest PSNR at the middle level. The absolute difference
    (averaged over the 3 channels) is scaled to 0..255 with `scale_to_full_range` (W2 s. 41),
    so the panel title also gives the true maximum error. `image_idx` selects the noise
    realization (module docstring).
    """
    _check_example(example)
    out_dir = Path(out_dir)
    written = []
    for kind, noisy in _middle_noisy(example, seed, image_idx).items():
        level = noise.NOISE_LEVELS[kind][MIDDLE_LEVEL]
        best_name, best = _rank_filters(_apply_filters(example, noisy))[0]
        difference = np.abs(example.astype(np.float64) - best.image.astype(np.float64)).mean(axis=2)

        path = out_dir / f"diff_{kind}.png"
        height, width = example.shape[:2]
        with _canvas(path, 1, 3, (4.2 * 3, 4.2 * height / width + 1.1), dpi=PHOTO_DPI) as (fig, axes):
            _show(axes[0, 0], example, "original")
            _show(axes[0, 1], best.image, f"{best_name} (best)\n{_score_text(best.psnr, best.ssim)}")
            _show(
                axes[0, 2],
                np.dstack([scale_to_full_range(difference)] * 3),
                f"|original − {best_name}|, scaled to 0–255\n(largest error: {difference.max():.1f} gray levels)",
            )
            fig.suptitle(f"{_noise_title(kind, level)}: what the best filter changed")
        written.append(path)
    return written


def plot_histograms(
    example: np.ndarray,
    out_dir: Path,
    seed: int = experiment.DEFAULT_SEED,
    *,
    image_idx: int = 0,
) -> list[Path]:
    """Write `hist_salt_pepper.png`: R/G/B histograms of the original, noisy and median_3.

    `image_idx` selects the noise realization (module docstring).
    """
    out_dir = Path(out_dir)
    kind = "salt_pepper"
    level = noise.NOISE_LEVELS[kind][MIDDLE_LEVEL]
    noisy = _middle_noisy(example, seed, image_idx)[kind]
    filtered = experiment.FILTERS["median_3"](noisy)
    panels = [
        ("Original", example),
        (f"Noisy ({_LEVEL_NAMES[kind]} = {level:g})", noisy),
        ("After median_3", filtered),
    ]

    path = out_dir / "hist_salt_pepper.png"
    with _canvas(path, 1, 3, (15, 4.6), sharey=True) as (fig, axes):
        levels = np.arange(256)
        for ax, (title, image) in zip(axes[0], panels):
            for index, (channel, color) in enumerate(_CHANNEL_COLORS.items()):
                counts = np.bincount(image[:, :, index].ravel(), minlength=256).astype(np.float64)
                counts[counts == 0] = np.nan  # empty bins are gaps, not drops to zero, on a log axis
                ax.plot(levels, counts, color=color, linewidth=1.3, alpha=0.9, label=channel)
            ax.set_title(title)
            ax.set_xlabel("Gray level")
            ax.set_xticks([0, 64, 128, 192, 255])
            # Log scale: the tall peaks of flat areas (sky) would hide the rare gray levels otherwise.
            ax.set_yscale("log")
        axes[0, 0].set_ylabel("Number of pixels (log scale)")
        axes[0, 0].legend(frameon=False, loc="lower center")
        fig.suptitle(f"{_noise_title(kind, level)}: histograms of the R, G and B channels")
    return [path]


def _log_spectrum_image(image: np.ndarray) -> np.ndarray:
    """log(1 + |F|) of the centered spectrum of the gray (channel-mean) image (W4 s. 39)."""
    gray = image.astype(np.float64).mean(axis=2)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))


def plot_spectra(
    example: np.ndarray,
    out_dir: Path,
    seed: int = experiment.DEFAULT_SEED,
    *,
    image_idx: int = 0,
) -> list[Path]:
    """Write `spectrum_periodic.png`: log(1 + |F|) of the noisy image and of the notch output.

    Our own display computation on the gray image: the DC term is kept (unlike the spectrum
    used inside the notch filter for peak detection). Both panels share one gray scale. The
    spikes are single pixels, so the peaks that `frequency.find_spectral_peaks` finds in the
    noisy spectrum are circled in both panels (in the notch output they have become dark).
    `image_idx` selects the noise realization (module docstring; the periodic noise itself is
    deterministic).
    """
    out_dir = Path(out_dir)
    kind = "periodic"
    level = noise.NOISE_LEVELS[kind][MIDDLE_LEVEL]
    noisy = _middle_noisy(example, seed, image_idx)[kind]
    spectra = [
        ("Noisy: log(1 + |F|)", _log_spectrum_image(noisy)),
        ("After notch filter: log(1 + |F|)", _log_spectrum_image(experiment.FILTERS["notch"](noisy))),
    ]
    low = min(float(s.min()) for _, s in spectra)
    high = max(float(s.max()) for _, s in spectra)
    height, width = example.shape[:2]
    # Peak offsets are relative to the fftshift center (H // 2, W // 2); imshow wants (x, y) = (col, row).
    peaks = frequency.find_spectral_peaks(noisy)
    spike_cols = [width // 2 + col for _, col in peaks]
    spike_rows = [height // 2 + row for row, _ in peaks]

    path = out_dir / "spectrum_periodic.png"
    with _canvas(path, 1, 2, (5.5 * 2, 5.5 * height / width + 0.8)) as (fig, axes):
        for ax, (title, spectrum) in zip(axes[0], spectra):
            ax.imshow(spectrum, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            ax.scatter(
                spike_cols, spike_rows, s=420, facecolors="none", edgecolors=_RING, linewidths=1.8
            )
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(
            f"{_noise_title(kind, level)}: the stripes are the circled spikes in the spectrum"
        )
    return [path]


def plot_zoom(
    example: np.ndarray,
    out_dir: Path,
    box: tuple[int, int, int] | None = None,
    seed: int = experiment.DEFAULT_SEED,
    *,
    image_idx: int = 0,
) -> list[Path]:
    """Write `zoom_{noise}.png`: the same crop of the original, noisy and the best two filters.

    `box` is (row, col, size): top-left corner and side length of a square crop. The default
    is a centered square of a quarter of the shorter image side. The two best filters are the
    two highest PSNR values (whole image) at the middle level. `image_idx` selects the noise
    realization (module docstring). Raises ValueError when the box does not fit inside the image.
    """
    _check_example(example)
    out_dir = Path(out_dir)
    height, width = example.shape[:2]
    if box is None:
        size = max(min(height, width) // 4, 1)
        box = ((height - size) // 2, (width - size) // 2, size)
    row, col, size = box
    if row < 0 or col < 0 or size < 1 or row + size > height or col + size > width:
        raise ValueError(f"box {box} does not fit in the {height}x{width} image")

    def crop(image: np.ndarray) -> np.ndarray:
        return image[row : row + size, col : col + size]

    written = []
    for kind, noisy in _middle_noisy(example, seed, image_idx).items():
        level = noise.NOISE_LEVELS[kind][MIDDLE_LEVEL]
        (first, first_result), (second, second_result) = _rank_filters(
            _apply_filters(example, noisy)
        )[:2]
        panels = [
            ("original", crop(example)),
            ("noisy", crop(noisy)),
            (f"{first}\n{first_result.psnr:.2f} dB (whole image)", crop(first_result.image)),
            (f"{second}\n{second_result.psnr:.2f} dB (whole image)", crop(second_result.image)),
        ]

        path = out_dir / f"zoom_{kind}.png"
        with _canvas(path, 1, 4, (3.6 * 4, 3.6 + 0.9)) as (fig, axes):
            for ax, (title, image) in zip(axes[0], panels):
                _show(ax, image, title, interpolation="nearest")
            fig.suptitle(
                f"{_noise_title(kind, level)}: zoom on a {size}×{size} crop at (row {row}, col {col})"
            )
        written.append(path)
    return written
