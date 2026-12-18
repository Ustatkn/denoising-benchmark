import csv
from pathlib import Path

import numpy as np
import pytest

import experiment
import metrics
import noise
import spatial

MAIN_KEYS = {"image", "noise", "level", "filter", "psnr", "ssim"}
CURVE_KEYS = {"noise", "level", "family", "param", "mse"}


def _gradient() -> np.ndarray:
    ramp = np.linspace(20, 235, 64).astype(np.uint8)
    return np.broadcast_to(ramp[np.newaxis, :, np.newaxis], (48, 64, 3)).copy()


def _checkerboard() -> np.ndarray:
    rows, cols = np.indices((48, 64))
    board = (((rows // 8) + (cols // 8)) % 2 * 200 + 25).astype(np.uint8)
    return np.repeat(board[:, :, np.newaxis], 3, axis=2)


@pytest.fixture(scope="module")
def images() -> dict[str, np.ndarray]:
    return {"checkerboard": _checkerboard(), "gradient": _gradient()}


@pytest.fixture(scope="module")
def main_rows(images):
    return experiment.run_main(images)


@pytest.fixture(scope="module")
def curve_rows(images):
    return experiment.run_error_curve(images)


def test_filters_names_and_order():
    assert list(experiment.FILTERS) == [
        "mean_3", "mean_5", "gaussian_3", "gaussian_5", "median_3", "median_5",
        "butterworth_60", "butterworth_30", "notch",
    ]  # fmt: skip


def test_run_main_row_count_and_keys(main_rows):
    assert len(main_rows) == 2 * 4 * 3 * 10  # images x noises x levels x (noisy + 9 filters)
    assert all(set(row) == MAIN_KEYS for row in main_rows)


def test_run_main_row_order_and_level_values(main_rows):
    # Images sorted, then NOISE_LEVELS order, then levels; 'noisy' first, then FILTERS order.
    expected = []
    for image in ["checkerboard", "gradient"]:
        for kind, levels in noise.NOISE_LEVELS.items():
            for level in levels:
                for name in ["noisy", *experiment.FILTERS]:
                    expected.append((image, kind, level, name))
    actual = [(r["image"], r["noise"], r["level"], r["filter"]) for r in main_rows]
    assert actual == expected


def test_run_main_is_deterministic(images, main_rows):
    assert experiment.run_main(images) == main_rows


def test_run_main_seed_changes_random_noise_only(images, main_rows):
    other = experiment.run_main(images, seed=7)
    assert other != main_rows

    def periodic(rows):
        return [r for r in rows if r["noise"] == "periodic"]

    assert periodic(other) == periodic(main_rows)  # periodic noise is deterministic


def test_noisy_baseline_uses_documented_seeding(images, main_rows):
    # image_idx = index in sorted keys, noise_idx = key order in NOISE_LEVELS, level_idx = position.
    cases = [
        ("checkerboard", 0, "gaussian", 0, 10),
        ("gradient", 1, "salt_pepper", 2, 0.10),
        ("gradient", 1, "speckle", 1, 0.2),
    ]
    for name, image_idx, kind, level_idx, level in cases:
        noise_idx = list(noise.NOISE_LEVELS).index(kind)
        rng = np.random.default_rng([2026, image_idx, noise_idx, level_idx])
        noisy = noise.apply_noise(images[name], kind, level, rng)
        row = next(
            r for r in main_rows
            if (r["image"], r["noise"], r["level"], r["filter"]) == (name, kind, level, "noisy")
        )  # fmt: skip
        assert row["psnr"] == metrics.psnr(images[name], noisy)
        assert row["ssim"] == metrics.ssim(images[name], noisy)


def test_noisy_image_is_public_and_follows_documented_seeding(images):
    img = images["gradient"]
    noise_idx = list(noise.NOISE_LEVELS).index("speckle")
    rng = np.random.default_rng([2026, 1, noise_idx, 2])
    expected = noise.apply_noise(img, "speckle", noise.NOISE_LEVELS["speckle"][2], rng)
    np.testing.assert_array_equal(experiment.noisy_image(img, 2026, 1, noise_idx, 2), expected)
    assert not hasattr(experiment, "_noisy_image")


def test_median_beats_noisy_on_salt_pepper(main_rows):
    def psnr_of(filter_name):
        row = next(
            r for r in main_rows
            if (r["image"], r["noise"], r["level"], r["filter"])
            == ("gradient", "salt_pepper", 0.05, filter_name)
        )  # fmt: skip
        return row["psnr"]

    assert psnr_of("median_3") > psnr_of("noisy")


def test_error_curve_shape(curve_rows):
    assert len(curve_rows) == 4 * 3 * (3 * 7 + 25)
    assert all(set(row) == CURVE_KEYS for row in curve_rows)


def test_error_curve_families_params_and_order(curve_rows):
    first_block = curve_rows[: 3 * 7 + 25]
    assert {(r["noise"], r["level"]) for r in first_block} == {("gaussian", 10)}
    pairs = [(r["family"], r["param"]) for r in first_block]
    expected = (
        [("mean", k) for k in range(3, 16, 2)]
        + [("gaussian", k) for k in range(3, 16, 2)]
        + [("median", k) for k in range(3, 16, 2)]
        + [("butterworth", d0) for d0 in range(10, 251, 10)]
    )
    assert pairs == expected
    assert [r["noise"] for r in curve_rows[:: 3 * 7 + 25]] == [
        kind for kind in noise.NOISE_LEVELS for _ in range(3)
    ]


def test_error_curve_is_deterministic(images, curve_rows):
    assert experiment.run_error_curve(images) == curve_rows


def test_error_curve_matches_own_filters_on_the_same_noisy_image():
    # One image, so "mean over images" is the image itself. Rebuild the noisy image with the
    # documented seeding and compare against our own filters (also proves scipy median == ours).
    img = _gradient()
    rows = experiment.run_error_curve({"only": img})
    noisy = noise.apply_noise(img, "gaussian", 10, np.random.default_rng([2026, 0, 0, 0]))

    def curve_mse(family: str, param: int) -> float:
        row = next(
            r for r in rows
            if (r["noise"], r["level"], r["family"], r["param"]) == ("gaussian", 10, family, param)
        )  # fmt: skip
        return row["mse"]

    assert curve_mse("median", 5) == metrics.mse(img, spatial.median_filter(noisy, 5))
    assert curve_mse("mean", 3) == metrics.mse(img, spatial.mean_filter(noisy, 3))
    assert curve_mse("gaussian", 7) == metrics.mse(img, spatial.gaussian_filter(noisy, 7))


def test_error_curve_mse_is_mean_over_images(images, curve_rows):
    # Periodic noise is deterministic, so a single-image run is reproducible whatever its index.
    singles = {name: experiment.run_error_curve({name: img}) for name, img in images.items()}

    def periodic(rows):
        return [r for r in rows if r["noise"] == "periodic"]

    combined = periodic(curve_rows)
    assert len(combined) == 3 * (3 * 7 + 25)
    for i, row in enumerate(combined):
        per_image = [periodic(rows)[i]["mse"] for rows in singles.values()]
        assert row["mse"] == pytest.approx(np.mean(per_image))


def test_write_csv_roundtrip(tmp_path: Path, main_rows):
    path = tmp_path / "main.csv"
    experiment.write_csv(main_rows, path)
    with path.open(newline="", encoding="utf-8") as handle:
        read = list(csv.reader(handle))
    assert read[0] == ["image", "noise", "level", "filter", "psnr", "ssim"]
    assert len(read) - 1 == len(main_rows)
    assert read[1][:4] == ["checkerboard", "gaussian", "10", "noisy"]
    assert float(read[1][4]) == main_rows[0]["psnr"]


def test_write_csv_creates_parent_directory(tmp_path: Path):
    path = tmp_path / "results" / "curve.csv"
    experiment.write_csv([{"a": 1, "b": 2.5}], path)
    assert path.read_text(encoding="utf-8").splitlines() == ["a,b", "1,2.5"]


def test_write_csv_rejects_empty_rows(tmp_path: Path):
    with pytest.raises(ValueError):
        experiment.write_csv([], tmp_path / "empty.csv")


def test_runners_reject_empty_image_dict():
    with pytest.raises(ValueError):
        experiment.run_main({})
    with pytest.raises(ValueError):
        experiment.run_error_curve({})
