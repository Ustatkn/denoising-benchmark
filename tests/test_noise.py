import numpy as np
import pytest

import noise


@pytest.fixture
def gray() -> np.ndarray:
    return np.full((256, 256, 3), 128, np.uint8)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_noise_levels_match_global_constraints():
    assert list(noise.NOISE_LEVELS) == ["gaussian", "salt_pepper", "speckle", "periodic"]
    assert noise.NOISE_LEVELS["gaussian"] == (10, 20, 30)
    assert noise.NOISE_LEVELS["salt_pepper"] == (0.02, 0.05, 0.10)
    assert noise.NOISE_LEVELS["speckle"] == (0.1, 0.2, 0.3)
    assert noise.NOISE_LEVELS["periodic"] == (20, 40, 60)


def test_gaussian_std_matches_sigma(gray, rng):
    noisy = noise.add_gaussian(gray, 30, rng)
    assert noisy.shape == gray.shape
    assert noisy.dtype == np.uint8
    assert np.std(noisy.astype(float) - 128) == pytest.approx(30, rel=0.05)


def test_gaussian_clips_instead_of_wrapping(rng):
    white = np.full((256, 256, 3), 255, np.uint8)
    noisy = noise.add_gaussian(white, 30, rng)
    assert noisy.max() == 255
    assert noisy.min() > 100


def test_salt_pepper_fraction_and_values(gray, rng):
    noisy = noise.add_salt_pepper(gray, 0.05, rng)
    assert noisy.shape == gray.shape
    assert noisy.dtype == np.uint8

    changed = np.any(noisy != gray, axis=-1)
    assert changed.mean() == pytest.approx(0.05, abs=0.005)

    pixels = noisy[changed]
    assert np.all(pixels[:, 0] == pixels[:, 1])
    assert np.all(pixels[:, 1] == pixels[:, 2])
    assert set(np.unique(pixels)) == {0, 255}


def test_salt_pepper_salt_and_pepper_equally_likely(gray, rng):
    noisy = noise.add_salt_pepper(gray, 0.10, rng)
    salt = np.count_nonzero(noisy[..., 0] == 255)
    pepper = np.count_nonzero(noisy[..., 0] == 0)
    assert salt / (salt + pepper) == pytest.approx(0.5, abs=0.05)


def test_speckle_is_multiplicative(gray, rng):
    black = np.zeros((256, 256, 3), np.uint8)
    assert np.all(noise.add_speckle(black, 0.3, rng) == 0)

    noisy = noise.add_speckle(gray, 0.2, rng)
    assert noisy.shape == gray.shape
    assert noisy.dtype == np.uint8
    assert noisy.astype(float).mean() == pytest.approx(128, abs=2)


def test_periodic_peak_at_expected_bin(gray):
    noisy = noise.add_periodic(gray, 40, cycles=(24, 24))
    assert noisy.shape == gray.shape
    assert noisy.dtype == np.uint8

    residual = noisy[..., 0].astype(float) - 128
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(residual)))
    center = (128, 128)
    spectrum[center] = 0  # ignore DC; only the off-center peak matters
    peak = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    offset = (peak[0] - center[0], peak[1] - center[1])
    assert offset in {(24, 24), (-24, -24)}


def test_periodic_stripes_are_diagonal_and_identical_across_channels(gray):
    noisy = noise.add_periodic(gray, 40, cycles=(24, 24))
    assert np.array_equal(noisy[..., 0], noisy[..., 1])
    assert np.array_equal(noisy[..., 1], noisy[..., 2])
    # With cx == cy the phase is constant along the anti-diagonal (row+1, col-1)
    # but changes along a row, so the stripes are diagonal, not horizontal/vertical.
    plane = noisy[..., 0].astype(int)
    along_stripe = np.abs(plane[1:, :-1] - plane[:-1, 1:])
    across_stripe = np.abs(plane[:, 1:] - plane[:, :-1])
    assert along_stripe.max() <= 1  # only rounding differences
    assert across_stripe.max() > 5


def test_same_seed_same_noise(gray):
    for kind in ("gaussian", "salt_pepper", "speckle"):
        level = noise.NOISE_LEVELS[kind][1]
        a = noise.apply_noise(gray, kind, level, np.random.default_rng(7))
        b = noise.apply_noise(gray, kind, level, np.random.default_rng(7))
        assert np.array_equal(a, b), kind


def test_apply_noise_dispatches_to_each_kind(gray):
    for kind, levels in noise.NOISE_LEVELS.items():
        out = noise.apply_noise(gray, kind, levels[0], np.random.default_rng(1))
        assert out.shape == gray.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, gray), kind


def test_apply_noise_rejects_unknown_kind(gray, rng):
    with pytest.raises(ValueError):
        noise.apply_noise(gray, "poisson", 1.0, rng)


def test_noise_never_modifies_read_only_input(gray, rng):
    original = gray.copy()
    gray.setflags(write=False)
    for kind, levels in noise.NOISE_LEVELS.items():
        noise.apply_noise(gray, kind, levels[2], rng)
    assert np.array_equal(gray, original)
