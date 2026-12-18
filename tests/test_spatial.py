import numpy as np
import pytest
import scipy.ndimage

import spatial

FILTERS = [spatial.mean_filter, spatial.gaussian_filter, spatial.median_filter]


@pytest.mark.parametrize("size", range(3, 16, 2))
def test_median_matches_scipy(size):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    expected = scipy.ndimage.median_filter(img, size=(size, size, 1), mode="mirror")
    np.testing.assert_array_equal(spatial.median_filter(img, size), expected)


def test_median_removes_isolated_pixel():
    img = np.zeros((9, 9, 3), np.uint8)
    img[4, 4] = 255
    assert not spatial.median_filter(img, 3).any()


def test_median_keeps_step_edge():
    img = np.zeros((8, 8, 3), np.uint8)
    img[:, 4:] = 255
    np.testing.assert_array_equal(spatial.median_filter(img, 3), img)


@pytest.mark.parametrize("filter_fn", [spatial.mean_filter, spatial.gaussian_filter])
@pytest.mark.parametrize("size", [3, 5])
def test_mean_and_gaussian_keep_constant_image(filter_fn, size):
    img = np.full((16, 16, 3), 77, np.uint8)
    np.testing.assert_array_equal(filter_fn(img, size), img)


def test_mean_filter_averages_window():
    img = np.zeros((5, 5, 3), np.uint8)
    img[2, 2] = 90  # a single bright pixel is spread over the 3x3 window: 90 / 9 = 10
    out = spatial.mean_filter(img, 3)
    assert (out[1:4, 1:4] == 10).all()
    assert out[0, 0, 0] == 0


def test_gaussian_kernel_is_exactly_size_by_size():
    img = np.zeros((15, 15, 3), np.uint8)
    img[7, 7] = 255
    for size in (3, 5):
        out = spatial.gaussian_filter(img, size)
        half = size // 2
        rows, cols = np.nonzero(out[:, :, 0])
        assert rows.min() >= 7 - half and rows.max() <= 7 + half
        assert cols.min() >= 7 - half and cols.max() <= 7 + half


@pytest.mark.parametrize("filter_fn", FILTERS)
@pytest.mark.parametrize("size", [4, 2, 1, 0, -3])
def test_filters_reject_even_or_too_small_size(filter_fn, size):
    img = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError):
        filter_fn(img, size)


@pytest.mark.parametrize("filter_fn", FILTERS)
@pytest.mark.parametrize("size", [3, 5])
def test_output_dtype_and_shape(filter_fn, size):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(20, 31, 3), dtype=np.uint8)
    out = filter_fn(img, size)
    assert out.dtype == np.uint8
    assert out.shape == img.shape


@pytest.mark.parametrize("filter_fn", FILTERS)
def test_filters_do_not_modify_read_only_input(filter_fn):
    img = np.random.default_rng(2).integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
    original = img.copy()
    img.setflags(write=False)
    filter_fn(img, 3)
    np.testing.assert_array_equal(img, original)
