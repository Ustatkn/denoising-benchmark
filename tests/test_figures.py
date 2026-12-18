import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

import experiment
import figures
import noise

NOISES = list(noise.NOISE_LEVELS)
MAX_PNG_BYTES = 2_000_000  # every figure must stay under 2 MB (decimal, the stricter reading)


def _synthetic_image() -> np.ndarray:
    """(96, 128, 3) uint8 image: smooth color gradients plus a bright block (read-only)."""
    rows, cols = np.indices((96, 128))
    img = np.stack(
        [60 + cols, 40 + 1.2 * rows + 0.3 * cols, 200 - 0.8 * cols], axis=2
    )
    img[30:60, 40:90] += 40
    img = np.clip(img, 0, 255).astype(np.uint8)
    img.setflags(write=False)
    return img


@pytest.fixture(scope="module")
def example() -> np.ndarray:
    return _synthetic_image()


@pytest.fixture(scope="module")
def main_rows(example):
    return experiment.run_main({"synthetic": example})


@pytest.fixture(scope="module")
def curve_rows(example):
    return experiment.run_error_curve({"synthetic": example})


@pytest.fixture(autouse=True)
def _no_open_figures():
    """Every test must leave matplotlib with no open figures (no memory leak)."""
    yield
    assert plt.get_fignums() == []


def test_all_figures_written(example, main_rows, curve_rows, tmp_path):
    out_dir = tmp_path / "figs"  # does not exist yet: the functions must create it
    paths = []
    paths += figures.plot_heatmaps(main_rows, out_dir)
    paths += figures.plot_error_curves(curve_rows, out_dir)
    paths += figures.plot_comparison_grid(example, out_dir, image_idx=1)
    paths += figures.plot_difference_images(example, out_dir, image_idx=1)
    paths += figures.plot_histograms(example, out_dir, image_idx=1)
    paths += figures.plot_spectra(example, out_dir, image_idx=1)
    paths += figures.plot_zoom(example, out_dir, box=(20, 30, 32), image_idx=1)

    expected = {
        *(f"heatmap_{metric}_{kind}.png" for metric in ("psnr", "ssim") for kind in NOISES),
        *(f"error_curve_{kind}.png" for kind in NOISES),
        *(f"grid_{kind}.png" for kind in NOISES),
        *(f"diff_{kind}.png" for kind in NOISES),
        "hist_salt_pepper.png",
        "spectrum_periodic.png",
        *(f"zoom_{kind}.png" for kind in NOISES),
    }
    assert {p.name for p in paths} == expected
    assert len(paths) == len(expected)  # no duplicates
    for path in paths:
        assert path.parent == out_dir
        assert 1024 < path.stat().st_size < MAX_PNG_BYTES, path


def test_each_function_returns_only_its_own_files(example, main_rows, tmp_path):
    paths = figures.plot_heatmaps(main_rows, tmp_path)
    assert sorted(p.name for p in paths) == sorted(
        f"heatmap_{m}_{k}.png" for m in ("psnr", "ssim") for k in NOISES
    )
    assert all(p.is_file() for p in paths)


def test_heatmaps_survive_infinite_psnr(main_rows, tmp_path):
    rows = [dict(r) for r in main_rows]
    # A perfect restoration (identical to the original) gives PSNR = inf.
    for row in rows:
        if row["noise"] == "gaussian" and row["filter"] == "mean_3":
            row["psnr"] = math.inf
    paths = figures.plot_heatmaps(rows, tmp_path)
    assert all(p.stat().st_size > 1024 for p in paths)


def test_mean_matrix_averages_over_images_and_ignores_inf():
    rows = [
        {"image": "a", "noise": "gaussian", "level": 10, "filter": "noisy", "psnr": 30.0, "ssim": 0.5},
        {"image": "b", "noise": "gaussian", "level": 10, "filter": "noisy", "psnr": 20.0, "ssim": 0.7},
        {"image": "a", "noise": "gaussian", "level": 20, "filter": "noisy", "psnr": math.inf, "ssim": 0.4},
        {"image": "b", "noise": "gaussian", "level": 20, "filter": "noisy", "psnr": 24.0, "ssim": 0.6},
        {"image": "a", "noise": "gaussian", "level": 30, "filter": "noisy", "psnr": math.inf, "ssim": 0.3},
        {"image": "b", "noise": "salt_pepper", "level": 0.02, "filter": "noisy", "psnr": 1.0, "ssim": 0.1},
    ]  # fmt: skip
    filters, levels, matrix = figures._mean_matrix(rows, "gaussian", "psnr")
    assert filters == ["noisy"]
    assert levels == [10, 20, 30]
    assert matrix[0, 0] == pytest.approx(25.0)  # mean of 30 and 20
    assert matrix[0, 1] == pytest.approx(24.0)  # inf is ignored, not averaged
    assert math.isnan(matrix[0, 2])  # only inf values -> no finite data
    _, _, ssim_matrix = figures._mean_matrix(rows, "gaussian", "ssim")
    assert ssim_matrix[0].tolist() == pytest.approx([0.6, 0.5, 0.3])


def test_highlighted_rows_let_noisy_win_ties():
    filters = ["noisy", "mean_3", "notch"]
    matrix = np.array(
        [
            [28.0, 20.0, 15.0],  # noisy
            [25.0, 24.0, 21.0],  # mean_3
            [28.0, 20.0, np.nan],  # notch == noisy in the first two columns
        ]
    )
    # Column 0: notch ties with noisy -> noisy. Column 1: mean_3 beats noisy.
    # Column 2: NaN is ignored -> mean_3.
    assert figures._highlighted_rows(filters, matrix) == [0, 1, 1]


def test_highlighted_rows_all_nan_column_has_no_highlight():
    matrix = np.array([[np.nan, 1.0], [np.nan, 2.0]])
    assert figures._highlighted_rows(["noisy", "mean_3"], matrix) == [-1, 1]


def test_heatmaps_reject_empty_rows(tmp_path):
    with pytest.raises(ValueError, match="main_rows"):
        figures.plot_heatmaps([], tmp_path)


def test_error_curves_reject_empty_rows(tmp_path):
    with pytest.raises(ValueError, match="curve_rows"):
        figures.plot_error_curves([], tmp_path)


def test_error_curve_window_axes_tick_every_window_size(curve_rows, tmp_path, monkeypatch):
    # Capture the x ticks of every axes just before the figure is closed.
    ticks_per_figure = []
    real_close = figures.plt.close

    def recording_close(fig):
        ticks_per_figure.append([(ax.get_xlabel(), list(ax.get_xticks())) for ax in fig.axes])
        real_close(fig)

    monkeypatch.setattr(figures.plt, "close", recording_close)
    figures.plot_error_curves(curve_rows, tmp_path)

    assert len(ticks_per_figure) == len(NOISES)
    for axes_ticks in ticks_per_figure:
        window_ticks = [ticks for label, ticks in axes_ticks if label.startswith("Window size")]
        assert len(window_ticks) == 3  # one per level
        for ticks in window_ticks:
            assert ticks == list(experiment.CURVE_SIZES)


def test_scale_to_full_range_matches_slide_formula():
    # W2 s. 41: f_m = f - min(f), f_s = 255 * f_m / max(f_m).
    values = np.array([[2.0, 4.0], [6.0, 10.0]])
    scaled = figures.scale_to_full_range(values)
    assert scaled.dtype == np.uint8
    assert scaled.tolist() == [[0, 64], [128, 255]]  # 255 * [0, 2, 4, 8] / 8, rounded


def test_scale_to_full_range_constant_input_is_black():
    scaled = figures.scale_to_full_range(np.full((3, 3), 7.0))
    assert scaled.dtype == np.uint8
    assert not scaled.any()


@pytest.mark.parametrize("image_idx", [0, 3])
def test_middle_noisy_uses_documented_seeding(example, image_idx):
    noisy = figures._middle_noisy(example, seed=2026, image_idx=image_idx)
    assert list(noisy) == NOISES
    for noise_idx, (kind, levels) in enumerate(noise.NOISE_LEVELS.items()):
        rng = np.random.default_rng([2026, image_idx, noise_idx, 1])  # middle level
        expected = noise.apply_noise(example, kind, levels[1], rng)
        np.testing.assert_array_equal(noisy[kind], expected)


def test_middle_noisy_rejects_negative_image_idx(example):
    with pytest.raises(ValueError, match="image_idx"):
        figures._middle_noisy(example, seed=2026, image_idx=-1)


def test_grid_titles_match_main_results_for_the_same_image(example):
    # Two-image dataset; the second image (sorted index 1) is the example of the figures.
    first = np.flipud(example).copy()
    dataset = {"a_first": first, "b_example": example}
    rows = experiment.run_main(dataset)
    image_idx = sorted(dataset).index("b_example")
    assert image_idx == 1

    noisy = figures._middle_noisy(example, seed=2026, image_idx=image_idx)["gaussian"]
    titles = dict(figures._grid_panels(example, noisy))
    for name in ("noisy", "median_3", "gaussian_5", "notch"):
        row = next(
            r for r in rows
            if (r["image"], r["noise"], r["level"], r["filter"]) == ("b_example", "gaussian", 20, name)
        )  # fmt: skip
        assert f"{name}\n{row['psnr']:.2f} dB / {row['ssim']:.3f}" in titles

    # With the default image_idx = 0 the figure shows a different noisy image.
    default_noisy = figures._middle_noisy(example, seed=2026)["gaussian"]
    assert not np.array_equal(default_noisy, noisy)


def test_rank_filters_puts_median_first_on_salt_and_pepper(example):
    noisy = figures._middle_noisy(example, seed=2026)["salt_pepper"]
    ranked = figures._rank_filters(figures._apply_filters(example, noisy))
    assert [name for name, _ in ranked][0].startswith("median")
    scores = [result.psnr for _, result in ranked]
    assert scores == sorted(scores, reverse=True)
    assert set(name for name, _ in ranked) == set(experiment.FILTERS)


def test_plot_zoom_rejects_box_outside_image(example, tmp_path):
    with pytest.raises(ValueError, match="box"):
        figures.plot_zoom(example, tmp_path, box=(80, 100, 32))  # 80+32 > 96 rows


def test_plot_zoom_default_box_is_inside_image(example, tmp_path):
    paths = figures.plot_zoom(example, tmp_path)
    assert len(paths) == len(NOISES)


def test_figure_functions_reject_bad_example(tmp_path):
    gray = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="example"):
        figures.plot_comparison_grid(gray, tmp_path)


def test_example_is_not_modified(example, tmp_path):
    # The fixture is read-only, so an in-place write anywhere would have raised; check content too.
    before = example.copy()
    figures.plot_difference_images(example, tmp_path)
    np.testing.assert_array_equal(example, before)
