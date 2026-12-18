"""Image loading: read photos from disk as RGB uint8 arrays with a fixed long side."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_image(path: Path, long_side: int = 512) -> np.ndarray:
    """Load an image as an (H, W, 3) uint8 RGB array.

    The EXIF orientation is applied first, then the image is resized so that
    its longer side equals `long_side` (aspect ratio preserved).
    """
    with Image.open(path) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = img.size
    scale = long_side / max(width, height)
    new_size = (round(width * scale), round(height * scale))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def load_dataset(raw_dir: Path, long_side: int = 512) -> dict[str, np.ndarray]:
    """Load every supported image in `raw_dir`, keyed by file stem and sorted by stem.

    Hidden files (names starting with ".") and subdirectories are ignored.
    Raises FileNotFoundError if no images are found and ValueError if a file
    has an unsupported extension or two files share the same stem.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {raw_dir}")

    files = sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.stem,
    )
    if not files:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    dataset: dict[str, np.ndarray] = {}
    for path in files:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {path.name} "
                f"(supported: {sorted(SUPPORTED_EXTENSIONS)})"
            )
        if path.stem in dataset:
            raise ValueError(f"Duplicate image name (stem): {path.stem}")
        dataset[path.stem] = load_image(path, long_side)
    return dataset
