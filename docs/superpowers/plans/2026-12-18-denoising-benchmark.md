# Denoising Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command adds 4 slide-defined noise types (3 levels each) to 8 RGB photos, cleans them with 9 filter settings, scores every result with PSNR and SSIM, and produces presentation-ready figures. Two reports explain the work.

**Architecture:** Small pure-function modules in `src/` (images → noise → spatial / frequency filters → metrics). `experiment.py` loops over them and writes CSVs; `figures.py` reads the CSVs plus one example image and writes PNGs. `run_all.py` chains both. Reports in `reports/` are written once, after the results exist.

**Tech Stack:** Python 3.13, NumPy, SciPy (`ndimage` filters, already a scikit-image dependency), scikit-image (SSIM, reference PSNR), Pillow (EXIF orientation, resize), matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-denoising-benchmark-design.md` (Turkish). Background: `../project-analysis.md`.

## Global Constraints

- Stay faithful to the slides. Anything that is not in the slides is marked ⚠️ in the reports.
- Metrics: **PSNR and SSIM only** (Week 6 s. 4–6). No ΔE or other metrics. The error curve uses MSE.
- RGB is processed **per channel** (Week 7 s. 32). No HSI or intensity-only processing.
- Images: 8 photos from `data/raw/`. Apply EXIF orientation first, then resize so the long side is 512 px (aspect kept). Store as `uint8` RGB.
- Noise levels:
  - `gaussian` σ = (10, 20, 30)
  - `salt_pepper` amount = (0.02, 0.05, 0.10)
  - `speckle` σ = (0.1, 0.2, 0.3)
  - `periodic` amplitude = (20, 40, 60)
- All outputs are clipped to [0, 255] `uint8`.
- Filter settings in the main experiment (9, none tuned on the data): `mean_3`, `mean_5`, `gaussian_3`, `gaussian_5`, `median_3`, `median_5`, `butterworth_60`, `butterworth_30`, `notch`. Butterworth uses order 2.
- A `noisy` baseline row is added per noisy image. Row count = 8 × 4 × 3 × (9 + 1) = **960**.
- Boundary handling: mirroring. This is SciPy `mode="mirror"`, which equals NumPy `np.pad(..., mode="reflect")`.
- Randomness: one master seed `2026`. Each (image, noise, level) gets its own `np.random.default_rng([2026, image_idx, noise_idx, level_idx])`.
- **Never commit `data/raw/` photos** (6 have GPS EXIF). Figures use only the example image `a462b749-2814-455f-b035-09e9ca746ff5` (mountain, no people).
- Code, comments and file names are in English. Type hints on public functions. Conventional Commits ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Reports: `reports/learning-report-tr.md` (Turkish, terms in English) and `reports/project-report-en.md`. Both are written in one pass after the results exist. Canva is out of scope.

## Review Focus

1. **Portrait phone photos:** they must load upright (EXIF orientation 6/8), not sideways. → Task 1 test `test_load_image_applies_exif_orientation`.
2. **uint8 overflow:** noise on bright pixels must clip at 255, not wrap around to dark values. → Task 2 test `test_gaussian_clips_instead_of_wrapping`.
3. **Non-square and odd-sized images in the FFT** (photos are 512×384; odd sizes appear in tests): the DC term must stay at the shifted center. → Task 4 test `test_butterworth_keeps_constant_image_odd_shape`.
4. **Notch false positives on clean natural images:** the notch must leave an image without periodic noise almost unchanged. → Task 4 tests `test_notch_leaves_clean_natural_image_almost_unchanged` and `test_no_peaks_in_gaussian_noise`.
5. **Stray files in `data/raw/`** (`.gitkeep`, `.DS_Store`, a HEIC): load the supported ones and fail clearly on unsupported images. → Task 1 test `test_load_dataset_skips_hidden_and_rejects_unsupported`.

---

### Task 1: Project setup and image loading

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `src/images.py`, `tests/test_images.py`

**Interfaces:**
- Produces:
  - `load_image(path: Path, long_side: int = 512) -> np.ndarray`, returning (H, W, 3) `uint8`.
  - `load_dataset(raw_dir: Path, long_side: int = 512) -> dict[str, np.ndarray]`, keyed by file stem and sorted by stem.

- [ ] **Step 1: Environment**

  `requirements.txt` lists `numpy`, `scipy`, `scikit-image`, `pillow`, `matplotlib`, `pytest` (unpinned for now; pin with `pip freeze` in Task 8).

  `pytest.ini`:
  ```ini
  [pytest]
  pythonpath = src
  testpaths = tests
  ```

  Run: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. Expected: installs without errors.

- [ ] **Step 2: Write the failing tests** in `tests/test_images.py`. Create the test images with Pillow in `tmp_path`.
  - `test_load_image_resizes_long_side`: a 1000×600 (W×H) RGB JPEG → shape `(307, 512, 3)`, dtype `uint8`.
  - `test_load_image_applies_exif_orientation`: a 600×400 JPEG saved with EXIF Orientation = 6 → shape `(512, 341, 3)`.
  - `test_load_image_converts_to_rgb`: an RGBA PNG and an "L" PNG → both have 3 channels.
  - `test_load_dataset_skips_hidden_and_rejects_unsupported`:
    - A dir with `a.jpg`, `b.png`, `.gitkeep` and `.DS_Store` → keys `["a", "b"]`.
    - Adding `c.heic` → `ValueError` whose message contains `c.heic`.
  - `test_load_dataset_empty_dir_raises`: a dir with only `.gitkeep` → `FileNotFoundError`.

- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_images.py -v`. Expected: FAIL (`ModuleNotFoundError: images`).

- [ ] **Step 4: Implement** `src/images.py`.
  - `ImageOps.exif_transpose` → `convert("RGB")` → `resize` with `Image.Resampling.LANCZOS`. The new size is `round(side * long_side / max(w, h))`.
  - Supported extensions (case-insensitive): `.jpg`, `.jpeg`, `.png`. Files starting with `.` are ignored.

- [ ] **Step 5: Run** `.venv/bin/pytest -v`. Expected: 5 passed. Then a real-data check: `.venv/bin/python -c "from pathlib import Path; from images import load_dataset; d=load_dataset(Path('data/raw')); print(len(d), {k: v.shape for k, v in d.items()})"`, run with `PYTHONPATH=src`. Expected: `8`, and every long side is 512.

- [ ] **Step 6: Commit** `feat: add project setup and image loading`. Run `git status` first: nothing under `data/raw/` except `.gitkeep`.

### Task 2: Noise models

**Files:**
- Create: `src/noise.py`, `tests/test_noise.py`

**Interfaces:**
- Consumes: (H, W, 3) `uint8` images from Task 1.
- Produces:
  - `NOISE_LEVELS: dict[str, tuple[float, float, float]]`, exactly the levels in Global Constraints, keys in the order `gaussian, salt_pepper, speckle, periodic`.
  - `add_gaussian(img, sigma, rng)`: I + N(0, σ²), slide W3.2 s. 49.
  - `add_salt_pepper(img, amount, rng)`: per pixel, all 3 channels are set to 0 or 255 together; salt and pepper are equally likely.
  - `add_speckle(img, sigma, rng)`: I·(1 + N(0, σ²)), slide W3.2 s. 49.
  - `add_periodic(img, amplitude, cycles=(24, 24))`: adds A·sin(2π(cx·x/W + cy·y/H)), the same pattern on all channels. Here x is the column, y the row, and `cycles = (cx, cy)` are whole cycles per image, so the peak falls exactly on a DFT bin.
  - `apply_noise(img, kind, level, rng)`: dispatches by `kind`.
  - All of these return (H, W, 3) `uint8`, compute in `float64` and clip to [0, 255].

- [ ] **Step 1: Write the failing tests.** Use `gray = np.full((256, 256, 3), 128, np.uint8)` and `rng = np.random.default_rng(0)`.
  - `test_gaussian_std_matches_sigma`: for σ = 30, `np.std(noisy.astype(float) - 128)` is within 5 % of 30.
  - `test_gaussian_clips_instead_of_wrapping`: an all-255 image with σ = 30 → `max == 255` and `min > 100`.
  - `test_salt_pepper_fraction_and_values`: amount 0.05 → the fraction of changed pixels is within ±0.005 of 0.05. At every changed pixel, all 3 channels are equal and in {0, 255}.
  - `test_speckle_is_multiplicative`: an all-zero image stays all zero, and on `gray` the mean stays within ±2 of 128.
  - `test_periodic_peak_at_expected_bin`: `add_periodic(gray, 40, cycles=(24, 24))` minus 128, channel 0 → the largest `abs(np.fft.fftshift(np.fft.fft2(...)))` value outside the center is at offset (row +24, col +24) or (−24, −24).
  - `test_same_seed_same_noise`: two calls with `default_rng(7)` give identical arrays.
  - `test_apply_noise_rejects_unknown_kind`: `ValueError`.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_noise.py -v`. Expected: FAIL (module missing).

- [ ] **Step 3: Implement** `src/noise.py` with the signatures above.

- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expected: all pass. Then save a throwaway `/tmp`-style check image in the session scratchpad (not in `figures/`): the example image × 4 kinds at the middle level. Look at it: the stripes must be diagonal and salt & pepper must be black/white, not colored.

- [ ] **Step 5: Commit** `feat: add slide-based noise models`.

### Task 3: Spatial filters (per RGB channel)

**Files:**
- Create: `src/spatial.py`, `tests/test_spatial.py`

**Interfaces:**
- Produces (all take and return (H, W, 3) `uint8`, and all raise `ValueError` for an even or < 3 `size`):
  - `mean_filter(img, size)`: `scipy.ndimage.uniform_filter(..., size=size, axes=(0, 1), mode="mirror")`.
  - `gaussian_filter(img, size)`:
    - σ = 0.3·((size − 1)·0.5 − 1) + 0.8 (σ = 0.8 for 3, 1.1 for 5).
    - `scipy.ndimage.gaussian_filter(..., sigma=σ, truncate=((size - 1) / 2) / σ, axes=(0, 1), mode="mirror")`, so the kernel is exactly size × size.
    - Mark this σ rule as a builder choice (⚠️) in the reports.
  - `median_filter(img, size)`: **our own implementation**. `np.pad(..., mode="reflect")` on rows and columns, then `np.lib.stride_tricks.sliding_window_view`, then `np.median` over the window axes, per channel.
  - Float results are rounded and clipped back to `uint8`.

- [ ] **Step 1: Write the failing tests.**
  - `test_median_matches_scipy`: on a random `uint8` (37, 53, 3) image, for sizes 3, 5 and 7, the result equals `scipy.ndimage.median_filter(img, size=(k, k, 1), mode="mirror")` exactly.
  - `test_median_removes_isolated_pixel`: a black (9, 9, 3) image with one white pixel → all zero (slide W3.2 s. 56a).
  - `test_median_keeps_step_edge`: left half 0, right half 255 → unchanged (s. 56c).
  - `test_mean_and_gaussian_keep_constant_image`: an all-77 image → unchanged.
  - `test_filters_reject_even_size`: `ValueError` for size 4.
  - `test_output_dtype_and_shape`: every filter returns `uint8` with the input shape.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_spatial.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement** `src/spatial.py`.

- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: add mean, gaussian and own median filters`.

### Task 4: Frequency-domain filters

**Files:**
- Create: `src/frequency.py`, `tests/test_frequency.py`

**Interfaces:**
- Produces:
  - `butterworth_lowpass(img, d0: float, order: int = 2) -> np.ndarray`:
    - H = 1 / (1 + (D/D0)^(2n)).
    - D is the distance from the `fftshift` center, at index `(H//2, W//2)`.
    - Applied per channel, real part of the inverse FFT, clipped to `uint8`.
  - `find_spectral_peaks(img, min_radius: int = 10, threshold: float = 4.0) -> list[tuple[int, int]]`:
    - Returns (row, col) offsets from the center.
    - Both symmetric partners of each peak are returned.
    - Returns `[]` when there are no peaks.
  - `notch_reject(img, radius: float = 3.0) -> np.ndarray`:
    - Builds a Butterworth notch, order 2, H = Π 1 / (1 + (radius / D_k)^4), over the found peaks.
    - Returns the input unchanged when no peaks are found.
- Peak detection algorithm (not determined by the signature):
  ```python
  # S = log1p(|fftshift(fft2(channel - channel.mean()))|) averaged over the 3 channels
  # background = scipy.ndimage.median_filter(S, size=15, mode="mirror")
  # candidates: (S - background) > threshold  AND  distance from center > min_radius
  # keep only local maxima of S within a 5x5 window (scipy.ndimage.maximum_filter)
  ```

- [ ] **Step 1: Write the failing tests.**
  - `test_butterworth_keeps_constant_image_odd_shape`: an all-90 (65, 49, 3) image with d0 = 10 → unchanged (max abs diff ≤ 1).
  - `test_butterworth_large_d0_is_identity`: random (64, 64, 3) image with d0 = 10 000 → max abs diff ≤ 1.
  - `test_butterworth_attenuates_high_frequency`: on a (128, 128, 3) image with a mid-gray base, `add_periodic(..., amplitude=50, cycles=(40, 0))`, then `butterworth_lowpass(d0=10)` → the std of (output − 128) is < 10 % of the input's std.
  - `test_notch_finds_periodic_peaks_non_square`: a (384, 512, 3) mid-gray image + `add_periodic(40, cycles=(24, 24))` → `set(find_spectral_peaks(x)) == {(24, 24), (-24, -24)}`.
  - `test_notch_removes_periodic_noise`: the same image → `notch_reject` output is within ±3 of 128 in the inner 80 % of the image.
  - `test_no_peaks_in_gaussian_noise`: mid-gray (256, 256, 3) + `add_gaussian(σ = 20)` → `[]`, and `notch_reject` returns the input unchanged.
  - `test_notch_leaves_clean_natural_image_almost_unchanged`: `skimage.data.astronaut()` → `psnr(img, notch_reject(img)) > 35` (uses Task 5's `psnr`; if Task 5 is not done yet, compute it inline with NumPy).

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_frequency.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement** `src/frequency.py`. If `test_notch_leaves_clean_natural_image_almost_unchanged` fails, tune only `threshold` / `min_radius` defaults, then rerun all frequency tests.

- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: add butterworth lowpass and own notch filter`.

### Task 5: Metrics

**Files:**
- Create: `src/metrics.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `mse(ref, test) -> float`: computed in float64 over all channels (W6 s. 5).
  - `psnr(ref, test, max_value: float = 255.0) -> float`: 10·log10(MAX² / MSE); `math.inf` when MSE = 0.
  - `ssim(ref, test) -> float`: `skimage.metrics.structural_similarity(ref, test, data_range=255, channel_axis=-1)`, which averages over channels.

- [ ] **Step 1: Write the failing tests.**
  - `test_psnr_slide_example`: ref all 0, test all 10 → `mse == 100` and `psnr ≈ 28.13` (abs 0.01) (W6 s. 5).
  - `test_psnr_matches_skimage`: random pair → equals `peak_signal_noise_ratio(..., data_range=255)` (rel 1e-9).
  - `test_identical_images`: `psnr == math.inf` and `ssim == 1.0`.
  - `test_ssim_drops_with_noise`: `ssim(img, add_gaussian(img, 30, rng)) < ssim(img, add_gaussian(img, 10, rng))` on `skimage.data.astronaut()`.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_metrics.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement** `src/metrics.py`.

- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: add mse, psnr and ssim metrics`.

### Task 6: Experiment runner

**Files:**
- Create: `src/experiment.py`, `tests/test_experiment.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `FILTERS: dict[str, Callable[[np.ndarray], np.ndarray]]`, the 9 names from Global Constraints, in that order.
  - `run_main(images: dict[str, np.ndarray], seed: int = 2026) -> list[dict]`. Each row has the keys `image, noise, level, filter, psnr, ssim`; the `noisy` baseline has `filter = "noisy"`.
  - `run_error_curve(images, seed: int = 2026) -> list[dict]`. Each row has the keys `noise, level, family, param, mse`, where `mse` is the mean over images.
    - Families: `mean`, `gaussian`, `median` with sizes 3, 5, …, 15, and `butterworth` with D0 = 10, 20, …, 250 (extended from 150, Ruling 6).
    - In this sweep `median` uses `scipy.ndimage.median_filter` for speed. Task 3 proves it is identical to ours; note this in the report.
  - `write_csv(rows: list[dict], path: Path) -> None`.
  - Noisy images are generated once per (image, noise, level) with the seeding rule from Global Constraints, and shared by all filters.

- [ ] **Step 1: Write the failing tests.** Use two synthetic (48, 64, 3) images: a gradient and a checkerboard.
  - `test_run_main_row_count_and_keys`: 2 × 4 × 3 × 10 = 240 rows with exactly the keys above.
  - `test_run_main_is_deterministic`: two runs → identical rows.
  - `test_median_beats_noisy_on_salt_pepper`: for the gradient image, salt & pepper level 0.05 → the PSNR of `median_3` is higher than the PSNR of `noisy`.
  - `test_error_curve_shape`: rows = 4 noises × 3 levels × (3 × 7 + 25) = 552 (D0 sweep extended to 250, Ruling 6).
  - `test_write_csv_roundtrip`: write, then read with the `csv` module → same row count and header.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_experiment.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement** `src/experiment.py`.

- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: add experiment runner and error-curve sweep`.

### Task 7: Figures

**Files:**
- Create: `src/figures.py`, `tests/test_figures.py`

**Interfaces:**
- Consumes: rows from Task 6 and the example image.
- Produces (each writes PNGs at 150 dpi into `out_dir` and returns the list of written paths):
  - `plot_heatmaps(main_rows, out_dir)` → `heatmap_{psnr|ssim}_{noise}.png`. Rows are filters (incl. `noisy`), columns are levels, cell = mean over images, annotated with 2 decimals (PSNR) or 3 decimals (SSIM).
  - `plot_error_curves(curve_rows, out_dir)` → `error_curve_{noise}.png`. One subplot per level, x = param, y = MSE, minimum marked like W5 s. 54 ("min at …").
  - `plot_comparison_grid(example, out_dir, seed=2026)` → `grid_{noise}.png`. Middle level: original, noisy, and the 9 filters, each titled with its PSNR / SSIM.
  - `plot_difference_images(example, out_dir, seed=2026)` → `diff_{noise}.png`. Shows |original − best filter|, scaled with f_m = f − min(f), f_s = 255·f_m / max(f_m) (W2 s. 41). "Best" = highest PSNR at the middle level.
  - `plot_histograms(example, out_dir, seed=2026)` → `hist_salt_pepper.png`: R/G/B histograms of original, noisy and `median_3`.
  - `plot_spectra(example, out_dir, seed=2026)` → `spectrum_periodic.png`: log(1 + |F|) of noisy and `notch` output (W4 s. 39).
  - `plot_zoom(example, out_dir, box=(row, col, size), seed=2026)` → `zoom_{noise}.png`: the same crop from original, noisy and the best two filters.

- [ ] **Step 1: Write the failing test** `test_all_figures_written`: run every function on a synthetic (96, 128, 3) image and tiny row sets from `run_main` / `run_error_curve` → every returned path exists and is larger than 1 KB.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_figures.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement** `src/figures.py`. Use `matplotlib.use("Agg")`, readable font sizes (≥ 11 pt), and slide-style titles.

- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: add result figures`.

### Task 8: Full run on the 8 photos

**Files:**
- Create: `run_all.py`, `README.md`
- Modify: `.gitignore` (stop ignoring `results/` and `figures/`; they are deliverables and only show the mountain example), `requirements.txt` (pin versions)

**Interfaces:**
- Consumes: everything above.
- `run_all.py`:
  1. `load_dataset(Path("data/raw"))`.
  2. `run_main` → `results/results.csv`.
  3. `run_error_curve` → `results/error_curve.csv`.
  4. Every `figures.py` function with the example `a462b749-2814-455f-b035-09e9ca746ff5`, writing to `figures/`. Zoom box: a region with snow, rock and trees, chosen after looking at the image.
  5. Print row counts and elapsed time.

- [ ] **Step 1: Run** `.venv/bin/python run_all.py`. Expected: `results.csv` has 960 data rows and `error_curve.csv` has 552. No warnings.
- [ ] **Step 2: Sanity checks** (print with pandas-free `csv`):
  - For every noise, `noisy` has the lowest mean PSNR or close to it.
  - Salt & pepper → the best filter is a median.
  - Periodic → `notch` is the best.

  If any of these fails, investigate (superpowers:systematic-debugging) before going on. Do not "fix" the data to match a hypothesis; a refuted hypothesis is a finding.
- [ ] **Step 3: Open and look at every PNG in `figures/`.** Check readability, correct labels, no people in crops, and that the stripes are gone after notch.
- [ ] **Step 4: Write `README.md`**: purpose, setup (`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`), run (`.venv/bin/python run_all.py`), test (`.venv/bin/pytest`), folder map, and a note that the photos are not in the repo.
- [ ] **Step 5: Pin** `requirements.txt` from `.venv/bin/pip freeze` (only the six direct packages). Run `.venv/bin/pytest -v`; all pass.
- [ ] **Step 6: Commit** `feat: add run_all pipeline and first results`. `git status` must show no `data/raw` files.

### Task 9: Reports (one pass)

**Files:**
- Create: `reports/learning-report-tr.md`, `reports/project-report-en.md`
- Modify: `../tools/build_pdfs.py` (parent folder, outside this repo)

**Interfaces:**
- Consumes: `results/*.csv`, `figures/*.png`, the spec, and the slides (cite as "Week N s. M").

- [ ] **Step 1: Make the PDF builder work for files in subfolders.**
  - In `build()`, add `<base href="{md_path.parent.as_uri()}/">` to `<head>`, so that relative image paths resolve.
  - Write the PDF next to the Markdown file (`md_path.with_suffix(".pdf")`). The existing notes in the parent root keep their current output location.
  - Run `python3 tools/build_pdfs.py GLOSSARY.md` in the parent folder. Expected: `GLOSSARY.pdf` is rebuilt as before.
- [ ] **Step 2: Write `reports/learning-report-tr.md`** (Turkish, terms in English, spec 5.7).
  - Per noise: what it is, how it forms, its slide formula, how `noise.py` generates it.
  - Per filter: how it works, the slide reference, how the code implements it. Our own median and notch get a step-by-step walk-through.
  - PSNR and SSIM with the Week 6 formulas and how to read them.
  - How to read each figure type.
  - Results and the hypothesis checks.
  - ⚠️ for non-slide items: notch name, the Gaussian σ rule, MSE on the curve axis, scipy median in the sweep, phone noise in the references (3 night photos).
- [ ] **Step 3: Write `reports/project-report-en.md`**: problem and research question, data, method, results (embedded heatmaps / curves / grids), hypothesis check, PSNR-vs-SSIM disagreements, limitations, conclusion.
- [ ] **Step 4: Build** `python3 tools/build_pdfs.py denoising-benchmark/reports/learning-report-tr.md denoising-benchmark/reports/project-report-en.md` from the parent folder. Render the pages to PNG and look at every page: images visible, tables not cut, no broken characters.
- [ ] **Step 5: Commit** `docs: add learning and project reports` (Markdown + PDFs).

### Task 10: Wrap-up

**Files:**
- Create: `CLAUDE.md` (repo: commands, folder map, conventions from Global Constraints)
- Modify: `../PROGRESS.md`, `../CLAUDE.md` (course-project section points to the repo and reports)

- [ ] **Step 1:** Write the files above. Keep each concise.
- [ ] **Step 2:** Run `.venv/bin/pytest -v` and `.venv/bin/python run_all.py` once more from a clean `results/` and `figures/`. Expected: identical CSVs (`git diff --stat results/` is empty).
- [ ] **Step 3: Commit** `docs: add project CLAUDE.md`, then push to `origin main` (no force-push).
