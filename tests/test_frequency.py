import numpy as np
import skimage.data

import frequency
import noise


def _psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """PSNR in dB for uint8 images (inline: Task 5's metrics module does not exist yet)."""
    mse = np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def test_butterworth_keeps_constant_image_odd_shape():
    img = np.full((65, 49, 3), 90, np.uint8)
    out = frequency.butterworth_lowpass(img, d0=10)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert _max_abs_diff(out, img) <= 1


def test_butterworth_large_d0_is_identity():
    img = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    out = frequency.butterworth_lowpass(img, d0=10_000)
    assert _max_abs_diff(out, img) <= 1


def test_butterworth_attenuates_high_frequency():
    gray = np.full((128, 128, 3), 128, np.uint8)
    noisy = noise.add_periodic(gray, amplitude=50, cycles=(40, 0))
    out = frequency.butterworth_lowpass(noisy, d0=10)
    input_std = np.std(noisy.astype(np.float64) - 128)
    output_std = np.std(out.astype(np.float64) - 128)
    assert output_std < 0.1 * input_std


def test_notch_finds_periodic_peaks_non_square():
    gray = np.full((384, 512, 3), 128, np.uint8)
    # A perfectly flat uint8 image gives exact rounding harmonics of the sinusoid; a faint noise floor hides them.
    floor = noise.add_gaussian(gray, 2, np.random.default_rng(0))
    noisy = noise.add_periodic(floor, 40, cycles=(24, 24))
    assert set(frequency.find_spectral_peaks(noisy)) == {(24, 24), (-24, -24)}


def test_notch_finds_periodic_peaks_on_natural_image():
    noisy = noise.add_periodic(skimage.data.astronaut(), amplitude=20, cycles=(24, 24))
    assert set(frequency.find_spectral_peaks(noisy)) == {(24, 24), (-24, -24)}


def test_notch_removes_periodic_noise():
    gray = np.full((384, 512, 3), 128, np.uint8)
    noisy = noise.add_periodic(gray, 40, cycles=(24, 24))
    out = frequency.notch_reject(noisy)
    height, width = out.shape[:2]
    dr, dc = height // 10, width // 10  # drop 10 % on each side -> inner 80 %
    inner = out[dr : height - dr, dc : width - dc].astype(np.int16)
    assert np.abs(inner - 128).max() <= 3


def test_no_peaks_in_gaussian_noise():
    gray = np.full((256, 256, 3), 128, np.uint8)
    noisy = noise.add_gaussian(gray, 20, np.random.default_rng(0))
    assert frequency.find_spectral_peaks(noisy) == []
    np.testing.assert_array_equal(frequency.notch_reject(noisy), noisy)


def test_notch_leaves_clean_natural_image_almost_unchanged():
    img = skimage.data.astronaut()
    assert _psnr(img, frequency.notch_reject(img)) > 35
