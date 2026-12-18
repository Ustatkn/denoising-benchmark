"""Run the whole benchmark: load the photos, write both CSVs and every figure.

Usage: .venv/bin/python run_all.py   (from the project root; takes several minutes)
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import experiment  # noqa: E402  (needs src/ on the path)
import figures  # noqa: E402
import images  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# The only photo shown in figures (mountain, no people).
EXAMPLE = "a462b749-2814-455f-b035-09e9ca746ff5"
# Zoom crop (row, col, size) on the 512x384 example: snow patches, bare rock and the tree line.
ZOOM_BOX = (232, 232, 96)


def main() -> None:
    start = time.perf_counter()

    dataset = images.load_dataset(RAW_DIR)
    if EXAMPLE not in dataset:
        raise FileNotFoundError(f"Example photo {EXAMPLE} not found in {RAW_DIR}")
    print(f"Loaded {len(dataset)} images from {RAW_DIR}")

    main_rows = experiment.run_main(dataset)
    experiment.write_csv(main_rows, RESULTS_DIR / "results.csv")
    print(f"results.csv: {len(main_rows)} rows ({time.perf_counter() - start:.0f} s)")

    curve_rows = experiment.run_error_curve(dataset)
    experiment.write_csv(curve_rows, RESULTS_DIR / "error_curve.csv")
    print(f"error_curve.csv: {len(curve_rows)} rows ({time.perf_counter() - start:.0f} s)")

    example = dataset[EXAMPLE]
    # Position in the sorted dataset: the figures then show the same noisy images as results.csv.
    image_idx = sorted(dataset).index(EXAMPLE)
    paths = figures.plot_heatmaps(main_rows, FIGURES_DIR)
    paths += figures.plot_error_curves(curve_rows, FIGURES_DIR)
    paths += figures.plot_comparison_grid(example, FIGURES_DIR, image_idx=image_idx)
    paths += figures.plot_difference_images(example, FIGURES_DIR, image_idx=image_idx)
    paths += figures.plot_histograms(example, FIGURES_DIR, image_idx=image_idx)
    paths += figures.plot_spectra(example, FIGURES_DIR, image_idx=image_idx)
    paths += figures.plot_zoom(example, FIGURES_DIR, box=ZOOM_BOX, image_idx=image_idx)
    print(f"figures: {len(paths)} PNG files in {FIGURES_DIR}")

    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
