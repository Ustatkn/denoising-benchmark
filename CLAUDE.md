# Denoising benchmark

Course project (SEC 401.1, ALKÜ): 4 noise models x 3 levels on 8 own RGB photos, 9 classic filters, scored with PSNR and SSIM. Design and plan: `docs/superpowers/`. Overview and setup details: `README.md`.

## Commands
- Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Tests (111): `.venv/bin/pytest` (`pytest.ini` puts `src/` on the path)
- Full run: `.venv/bin/python run_all.py` (~6.5 min; needs the photos in `data/raw/`). Writes `results/results.csv` (960 rows), `results/error_curve.csv` (552 rows) and 26 PNGs in `figures/`.
- Report PDFs (run from the parent folder `~/ALKÜ Dersler/Image Processing/`, uses pandoc + Playwright Chromium):
  `python3 tools/build_pdfs.py denoising-benchmark/reports/project-report-en.md denoising-benchmark/reports/learning-report-tr.md`
  The PDF is written next to the Markdown file; relative image paths work (`<base href>`).

## Folder map
- `src/`: `images` (load, EXIF, resize), `noise`, `spatial` (mean, Gaussian, own median), `frequency` (Butterworth, own notch), `metrics` (MSE, PSNR, SSIM), `experiment` (main run, error-curve sweep, CSV), `figures`
- `run_all.py`: orchestrates everything. `tests/`: one test file per module.
- `results/`, `figures/`: committed outputs of the full run. `reports/`: `project-report-en.md` (EN) and `learning-report-tr.md` (TR, terms in English) + PDFs.

## Conventions
- Code, comments, file names in English. Type hints on public functions. Functions never modify inputs in place: `load_image` may return read-only arrays (side effect of `np.asarray` on a PIL image), and filters never write to their input.
- RGB is filtered **per channel** (Week 7 s. 32). Borders: mirror (SciPy `mode="mirror"` = `np.pad(..., mode="reflect")`).
- Every output is rounded (`np.rint`) and clipped to `uint8` [0, 255].
- Metrics: **PSNR and SSIM only** (Week 6 s. 4-6); the error curve uses MSE. No other metrics.
- Seeding: master seed 2026; each (image, noise, level) uses `np.random.default_rng([2026, image_idx, noise_idx, level_idx])`. `image_idx` must be the index in the **sorted** dataset (`sorted(dataset).index(name)`), `noise_idx` the position in `noise.NOISE_LEVELS`. Otherwise figures and `results.csv` show different noisy images.
- Slides are the source of truth: cite them as "Week N s. M". Anything not in the slides (own design choices) is marked ⚠️ in the reports.
- The 9 filter settings in the main experiment are fixed up front and not tuned on the data.
- Results are deterministic: a clean re-run must leave `git status results figures` empty (CSVs and PNGs byte-identical).

## Privacy
- `data/raw/` photos are never committed (GPS EXIF, public repo); `.gitignore` covers them. Check `git status` before every commit.
- Figures use only the mountain example `a462b749-2814-455f-b035-09e9ca746ff5` (no people).

## Git
- Conventional Commits, commit on `main`, no force-push.
