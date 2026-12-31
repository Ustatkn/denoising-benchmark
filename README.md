# Denoising benchmark

Course project for SEC 401.1 *Basic Methods and Principles in Image Processing* (ALKÜ).

Four noise models (Gaussian, salt & pepper, speckle, periodic), each at three levels, are added to
8 RGB photos (4 provided by the team, 4 from Pinterest, see `data/photo-credits.md`). Nine classic filters (mean, Gaussian and median in the spatial domain,
Butterworth low-pass and a notch filter in the frequency domain) try to remove the noise, and
every result is scored against the clean photo with PSNR and SSIM. A second experiment sweeps the
filter strength (window size, cutoff D0) and plots the MSE, to show where each filter stops
helping. RGB images are filtered per channel.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Run

Put the photos (`.jpg`, `.jpeg` or `.png`) in `data/raw/`, then:

```bash
.venv/bin/python run_all.py
```

This writes `results/results.csv` (960 rows), `results/error_curve.csv` (552 rows) and the PNG
figures in `figures/`. It takes several minutes (the error-curve sweep is the slow part).

## Test

```bash
.venv/bin/pytest
```

## Folder map

| Path | Contents |
|---|---|
| `src/images.py` | Load photos: EXIF orientation, resize to a 512 px long side, `uint8` RGB |
| `src/noise.py` | The four noise models and their levels |
| `src/spatial.py` | Mean, Gaussian and median filters (mirror border) |
| `src/frequency.py` | Butterworth low-pass and the notch reject filter |
| `src/metrics.py` | MSE, PSNR, SSIM |
| `src/experiment.py` | Main experiment, error-curve sweep, CSV writer |
| `src/figures.py` | Heatmaps, error curves and the example-image figures |
| `run_all.py` | Runs everything above in order |
| `tests/` | pytest suite |
| `results/` | Output CSVs |
| `figures/` | Output PNGs |
| `docs/design.md` | Design document |
| `data/raw/` | The photos (not in the repository) |

## Photos are not in the repository

The photos in `data/raw/` are personal or belong to others, so they are git-ignored. The committed
`results/` and `figures/` are the outputs of the full run; the figures only show one photo (a
rainbow over the city). `run_all.py` needs that example photo
(`EXAMPLE` in `run_all.py`), so to run it on your own photos, set `EXAMPLE` and `ZOOM_BOX` to one
of them. The numbers will then differ from the committed CSVs.
