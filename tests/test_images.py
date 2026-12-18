from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from images import load_dataset, load_image

EXIF_ORIENTATION_TAG = 0x0112


def _save_rgb_jpeg(path: Path, size: tuple[int, int]) -> None:
    Image.new("RGB", size, (120, 80, 200)).save(path, format="JPEG")


def test_load_image_resizes_long_side(tmp_path: Path) -> None:
    path = tmp_path / "wide.jpg"
    _save_rgb_jpeg(path, (1000, 600))  # (W, H)

    img = load_image(path)

    assert img.shape == (307, 512, 3)
    assert img.dtype == np.uint8


def test_load_image_applies_exif_orientation(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    pil = Image.new("RGB", (600, 400), (10, 20, 30))  # (W, H)
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = 6  # rotate 90 deg clockwise for display
    pil.save(path, format="JPEG", exif=exif)

    img = load_image(path)

    assert img.shape == (512, 341, 3)


def test_load_image_converts_to_rgb(tmp_path: Path) -> None:
    rgba_path = tmp_path / "rgba.png"
    gray_path = tmp_path / "gray.png"
    Image.new("RGBA", (64, 48), (255, 0, 0, 128)).save(rgba_path)
    Image.new("L", (64, 48), 77).save(gray_path)

    assert load_image(rgba_path).shape[2] == 3
    assert load_image(gray_path).shape[2] == 3


def test_load_dataset_skips_hidden_and_rejects_unsupported(tmp_path: Path) -> None:
    _save_rgb_jpeg(tmp_path / "a.jpg", (40, 30))
    Image.new("RGB", (40, 30)).save(tmp_path / "b.png")
    (tmp_path / ".gitkeep").touch()
    (tmp_path / ".DS_Store").write_bytes(b"\x00")

    dataset = load_dataset(tmp_path)
    assert list(dataset) == ["a", "b"]

    (tmp_path / "c.heic").write_bytes(b"not an image")
    with pytest.raises(ValueError, match=r"c\.heic"):
        load_dataset(tmp_path)


def test_load_dataset_empty_dir_raises(tmp_path: Path) -> None:
    (tmp_path / ".gitkeep").touch()

    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path)
