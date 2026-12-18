import math

import numpy as np
import pytest
import skimage.data
from skimage.metrics import peak_signal_noise_ratio

import metrics
import noise


def test_psnr_slide_example():
    # Week 6 s. 5: error of 10 gray levels everywhere -> MSE = 100, PSNR = 28.13 dB.
    ref = np.zeros((16, 16, 3), np.uint8)
    test = np.full((16, 16, 3), 10, np.uint8)
    assert metrics.mse(ref, test) == 100
    assert metrics.psnr(ref, test) == pytest.approx(28.13, abs=0.01)


def test_mse_does_not_wrap_around_in_uint8():
    ref = np.full((4, 4, 3), 5, np.uint8)
    test = np.full((4, 4, 3), 250, np.uint8)
    assert metrics.mse(ref, test) == 245**2
    assert metrics.mse(test, ref) == 245**2


def test_psnr_matches_skimage():
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    test = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    expected = peak_signal_noise_ratio(ref, test, data_range=255)
    assert metrics.psnr(ref, test) == pytest.approx(expected, rel=1e-9)


def test_psnr_uses_max_value():
    ref = np.zeros((8, 8, 3), np.uint8)
    test = np.full((8, 8, 3), 10, np.uint8)
    assert metrics.psnr(ref, test, max_value=1.0) == pytest.approx(10 * math.log10(1.0 / 100))


def test_identical_images():
    img = np.random.default_rng(1).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    assert metrics.mse(img, img) == 0
    assert metrics.psnr(img, img) == math.inf
    assert metrics.ssim(img, img) == 1.0


def test_ssim_drops_with_noise():
    img = skimage.data.astronaut()
    rng = np.random.default_rng(2)
    mild = metrics.ssim(img, noise.add_gaussian(img, 10, rng))
    strong = metrics.ssim(img, noise.add_gaussian(img, 30, rng))
    assert strong < mild < 1.0


def test_metrics_return_python_floats():
    ref = np.zeros((16, 16, 3), np.uint8)
    test = np.full((16, 16, 3), 10, np.uint8)
    assert type(metrics.mse(ref, test)) is float
    assert type(metrics.psnr(ref, test)) is float
    assert type(metrics.ssim(ref, test)) is float


@pytest.mark.parametrize("metric", [metrics.mse, metrics.psnr, metrics.ssim])
def test_shape_mismatch_raises(metric):
    ref = np.zeros((16, 16, 3), np.uint8)
    test = np.zeros((16, 8, 3), np.uint8)
    with pytest.raises(ValueError, match="shape"):
        metric(ref, test)
