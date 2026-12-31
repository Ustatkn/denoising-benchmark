# Which Filter for Which Noise? A Denoising Benchmark on RGB Photos

SEC 401.1 Basic Methods and Principles in Image Processing (ALKÜ) · Project Final Report

**Abstract.** We added the four noise models from the lectures (Gaussian, salt & pepper, speckle, periodic) to 8 RGB photos, each at three strengths. We then removed the noise with nine fixed filter settings: mean, Gaussian and median filters (3×3 and 5×5), a Butterworth lowpass filter (D0 = 60 and 30) and our own notch reject filter. Every result was scored against the clean photo with PSNR and SSIM, which gives 960 measurements. A second experiment sweeps the filter strength and records the MSE. No single filter suits every noise. The 3×3 median filter is clearly best for salt & pepper noise (27.9 dB on average, against 18.1 dB for the noisy image), and the notch filter is clearly best for periodic noise (+15.0 dB on average). For Gaussian and speckle noise a Gaussian filter has the best mean PSNR at every level, but at the weakest level its gain is almost zero and the seven other smoothing filters make the photo worse. The error curves show why: at that level these settings smooth too much, while a mild Butterworth lowpass (D0 ≈ 200) clearly beats the noisy image.

Slide references are given as "Week N s. M". Items marked **⚠️** are not from the slides: they are our own design choices or library details. They are collected in Appendix A.

## 1. Problem and research question

The lectures introduce several noise models (Week 3.2 s. 47–50, Week 4 s. 5) and several smoothing filters in the spatial domain (Week 3.2) and in the frequency domain (Week 5). The slides also suggest which filter suits which noise: a median for salt & pepper noise (Week 3.2 s. 52, 55–57), and frequency-domain filtering for periodic noise (Week 3.2 s. 50). This project tests these statements quantitatively on a small photo set.

> **Research question:** Which filter gives the best result for which noise type and at which noise level?

Hypotheses, stated before the run:

- **H1.** For salt & pepper noise, a median filter is best (Week 3.2 s. 52, 57).
- **H2.** For Gaussian noise, a Gaussian or mean filter is best (Week 3.2 s. 50, Week 5 s. 55).
- **H3.** For periodic noise, the notch filter is best, and spatial filters are not enough (Week 3.2 s. 50, Week 4 s. 5).
- **H4.** The best window size or cutoff changes with the noise level (Week 5 s. 54–55).
- **H5.** Every filter improves on the noisy image, i.e. `noisy` has the lowest score or close to it (sanity check of the plan).

## 2. Data

- **Photos.** 8 photos: four provided by the group (a rainbow, a New Year tree, a stone arch, an aqueduct) and four taken from Pinterest (an aircraft wing, a beach sunset, the Galata tram, New York at night). The sources are listed in `data/photo-credits.md`; the photographers of the Pinterest photos are unknown. The photos are not published, because they are personal or belong to others.
- **Preprocessing** (`src/images.py`).
  - The EXIF orientation is applied first.
  - The image is then resized so that the long side is 512 px, keeping the aspect ratio (⚠️ LANCZOS resampling).
  - The result is stored as `uint8` RGB.
- **Reference.** The resized photo is the clean reference of the experiment. ⚠️ It is not guaranteed to be noise-free: it may contain the camera's sensor noise and JPEG artifacts. Two of the eight photos are night shots, where sensor noise is usually higher, and the processing history of the Pinterest photos is unknown. The experiment therefore measures how well a filter undoes *the noise we added*.
- **Example photo.** All example figures use one photo: a rainbow over the city, 384×512 px (W×H). All 8 photos are portrait with a height of 512 px; the widths are 384 (five photos), 339 (one) and 288 (two). Heatmaps and error curves are averages over all 8 photos.

## 3. Method

### 3.1 Noise models (`src/noise.py`)

| Noise | Slide model | Implementation | Levels ⚠️ |
|---|---|---|---|
| Gaussian | `I + Noise`, normally distributed (Week 3.2 s. 49) | `I + N(0, σ²)`, drawn per pixel and per channel | σ = 10, 20, 30 |
| Salt & pepper | randomly distributed black and white pixels (Week 3.2 s. 48) | One uniform draw per pixel: below amount/2 the pixel becomes 0, above 1 − amount/2 it becomes 255. All 3 channels are set together, so the impulses are never colored. | amount = 0.02, 0.05, 0.10 |
| Speckle | `I · (1 + Noise)` (Week 3.2 s. 49) | `I · (1 + N(0, σ²))`, drawn per pixel and per channel. ⚠️ The slide only says "random noise"; the Gaussian distribution of the factor is our choice. | σ = 0.1, 0.2, 0.3 |
| Periodic | periodic disturbance (Week 3.2 s. 50, Week 4 s. 5) | `A · sin(2π(24x/W + 24y/H))`, the same on all channels. ⚠️ The frequency and angle are our choice. Whole cycles put the spike exactly on one DFT bin. | A = 20, 40, 60 |

- σ = 10 matches the `A + 10*randn(512)` example on Week 5 s. 54.
- ⚠️ After adding noise, and also after every filter, values are rounded with `np.rint`, clipped to [0, 255] and stored as `uint8`.
- ⚠️ Each (image, noise, level) cell uses its own generator, `np.random.default_rng([2026, image_idx, noise_idx, level_idx])`. The noisy image is generated once per cell and shared by all filters, so every filter sees exactly the same noise and the run is reproducible.

### 3.2 Filters (`src/spatial.py`, `src/frequency.py`)

All filters process each RGB channel separately, the first approach on Week 7 s. 32. Spatial filters handle the image border by mirroring (Week 3.2 s. 34). ⚠️ We use the variant that does not repeat the edge pixel (SciPy `mode="mirror"`).

| Label | Filter | Source | Settings and implementation |
|---|---|---|---|
| `mean_3`, `mean_5` | Mean (box) | Week 3.2 s. 19–27 | 3×3, 5×5. `scipy.ndimage.uniform_filter` |
| `gaussian_3`, `gaussian_5` | Gaussian | Week 3.2 s. 39 | ⚠️ σ = 0.3·((size−1)·0.5−1)+0.8, i.e. 0.8 and 1.1. ⚠️ The kernel is truncated to exactly size×size. |
| `median_3`, `median_5` | Median | Week 3.2 s. 55–57 | Our own implementation: reflect padding, `sliding_window_view`, `np.median`. A test shows it is identical to SciPy's median. |
| `butterworth_60`, `butterworth_30` | Butterworth lowpass | Week 5 s. 29–30 | Order 2, as on Week 5 s. 30. ⚠️ `H = 1/(1+(D/D0)^(2n))` (textbook form; the slides show only the curve). Implemented with the NumPy FFT on the `fftshift`-ed spectrum. |
| `notch` | ⚠️ Notch reject (own design) | idea: Week 3.2 s. 50, Week 4 s. 5 | Peak detection on the spectrum, then a Butterworth notch over each peak (details below). |

- ⚠️ **The settings were fixed in advance and are not tuned on the data.** Spatial windows are 3×3 and 5×5, and the Butterworth cutoff is D0 = 60 (mild) or 30 (strong). The best settings are studied separately with the error curves (Section 3.4).
- ⚠️ **Notch filter.** The name "notch" does not appear in the slides; the slides only say that periodic noise can be removed in the frequency domain. Our design:
  1. Compute the log magnitude spectrum `log(1+|F|)` of each mean-removed channel and average it over the three channels.
  2. Estimate the background with a 15×15 median of that spectrum.
  3. A bin is a peak when it rises more than **3.0** above the background (a factor of about 20 in magnitude), lies more than 10 bins from the center, and is the maximum of its 5×5 neighborhood.
  4. Each peak is removed with a Butterworth notch of radius 3 and order 2: `H = Π_k D_k⁴/(D_k⁴ + 3⁴)`.
- **Behavior of the notch filter.**
  - When no peak is found, the input is returned unchanged.
  - The threshold was lowered from 4.0 to 3.0 because 4.0 missed a periodic pattern on the scikit-image `astronaut` test image (its peak height was 3.92).
  - On our 8 clean photos the detector finds no peaks.
  - On every periodic image it finds the two stripe peaks at (24, 24) and (−24, −24).
  - On the two darkest photos (New Year tree, New York) it also finds a second harmonic at (48, 48) and (−48, −48) at A = 40 and 60, and on the aircraft wing a third harmonic at (72, 72) and (−72, −72) at A = 60. Clipping creates these harmonics. None appears on the example photo.

### 3.3 Metrics (`src/metrics.py`)

- **MSE** is computed over all pixels and all three channels, and **PSNR** = `10·log10(255²/MSE)` (Week 6 s. 5). As a check, the slide's example MSE = 100 gives 28.13 dB.
- **SSIM** uses the formula on Week 6 s. 6, computed in local windows and averaged. ⚠️ We use scikit-image's `structural_similarity` with `data_range=255`. The library's defaults apply: a 7×7 uniform window, C1 = (0.01·255)², C2 = (0.03·255)², and the score is the mean over the three channels.
- Following the design, only these two metrics are used.

### 3.4 Experiments

- **Main experiment** (`results/results.csv`). 8 images × 4 noises × 3 levels × (9 filters + the unfiltered `noisy` baseline) = **960 rows**. The `noisy` row shows whether a filter helps at all.
- **Error-curve sweep** (`results/error_curve.csv`, 552 rows). This follows the "error vs. window" plots on Week 5 s. 54–55. The sweep records the MSE averaged over the 8 photos.
  - Mean, Gaussian and median filters use windows 3, 5, …, 15.
  - Butterworth uses D0 = 10, 20, …, 250. ⚠️ The sweep was extended from 150 to 250, because several minima sat at the old edge.
  - ⚠️ The y axis is MSE; the slide plots have no axis label.
  - ⚠️ The sweep uses SciPy's median for speed. We showed that it gives identical output to our own median.
- **Reproducibility.** `run_all.py` produces both CSV files and all 26 figures in one run of several minutes.

## 4. Results

### 4.1 Main experiment

<p><img src="../figures/heatmap_psnr_gaussian.png" width="49%"> <img src="../figures/heatmap_psnr_salt_pepper.png" width="49%"><br><img src="../figures/heatmap_psnr_speckle.png" width="49%"> <img src="../figures/heatmap_psnr_periodic.png" width="49%"></p>

*Figure 1. Mean PSNR over the 8 photos (rows: filters, columns: noise levels). The best value per column is bold. The `noisy` row competes too and wins ties.*

<p><img src="../figures/heatmap_ssim_gaussian.png" width="49%"> <img src="../figures/heatmap_ssim_salt_pepper.png" width="49%"><br><img src="../figures/heatmap_ssim_speckle.png" width="49%"> <img src="../figures/heatmap_ssim_periodic.png" width="49%"></p>

*Figure 2. Mean SSIM over the 8 photos, same layout as Figure 1.*

**Table 1.** Best setting per cell (mean over 8 photos; PSNR in dB / SSIM). For the three random noises `notch` is left out, because it equals `noisy` there.

| Noise | Level | noisy | Best by PSNR | Best by SSIM |
|---|---|---|---|---|
| Gaussian | σ = 10 | 28.44 / 0.702 | gaussian_3 28.80 | gaussian_3 0.833 |
| Gaussian | σ = 20 | 22.62 / 0.478 | gaussian_3 26.81 | gaussian_5 0.711 |
| Gaussian | σ = 30 | 19.29 / 0.353 | gaussian_5 24.91 | butterworth_60 0.630 |
| Salt & pepper | 0.02 | 21.75 / 0.681 | median_3 28.20 | median_3 0.872 |
| Salt & pepper | 0.05 | 17.76 / 0.434 | median_3 27.98 | median_3 0.868 |
| Salt & pepper | 0.10 | 14.74 / 0.260 | median_3 27.38 | median_3 0.859 |
| Speckle | σ = 0.1 | 28.61 / 0.789 | gaussian_3 28.64 | gaussian_3 0.850 |
| Speckle | σ = 0.2 | 22.78 / 0.637 | gaussian_3 26.56 | gaussian_3 0.761 |
| Speckle | σ = 0.3 | 19.43 / 0.526 | gaussian_5 24.63 | gaussian_5 0.693 |
| Periodic | A = 20 | 25.44 / 0.635 | notch 41.89 | notch 0.957 |
| Periodic | A = 40 | 19.66 / 0.404 | notch 34.83 | notch 0.914 |
| Periodic | A = 60 | 16.33 / 0.279 | notch 29.75 | notch 0.852 |

- **For salt & pepper and periodic noise the winners also hold for individual photos.**
  - median_3 has the best PSNR in 22 of the 24 salt & pepper cells (8 photos × 3 levels); gaussian_3 wins the other two, both at amount 0.02.
  - notch is best in all 24 periodic cells.
- **For Gaussian and speckle noise the winner depends on the photo.**
  - At Gaussian σ = 20, gaussian_3 wins on 6 photos and gaussian_5 on 2. At σ = 30 they win 4 each, and their means are nearly equal (24.87 and 24.91 dB).
  - At speckle σ = 0.2, gaussian_3 wins on 4 photos, gaussian_5 on 2, and the unfiltered image on the 2 night shots. Speckle adds little error in dark regions, so the blur costs more than it removes.
- **On average, speckle behaves much like Gaussian noise here.** Its error is σ·I, and the photos have a root-mean-square brightness of about 105. So speckle σ = 0.1 gives a similar noisy MSE to Gaussian σ = 10 (102.5 and 93.5).
- **Notch on the three random noises.** It is byte-identical to `noisy` in all 72 cells, because the detector finds no peaks.

### 4.2 Error curves

![Error curve, Gaussian noise](../figures/error_curve_gaussian.png)

*Figure 3. MSE against filter strength for Gaussian noise (mean over 8 photos, ★ = minimum). Top: window size. Bottom: Butterworth D0.*

![Error curve, salt & pepper noise](../figures/error_curve_salt_pepper.png)

*Figure 4. Error curves for salt & pepper noise.*

![Error curve, periodic noise](../figures/error_curve_periodic.png)

*Figure 5. Error curves for periodic noise. The speckle curves (`figures/error_curve_speckle.png`) are nearly identical to Figure 3.*

- **Spatial filters on random noise.** For Gaussian and speckle noise, every spatial curve has its minimum at the smallest window, 3×3. For salt & pepper noise the linear filters need larger windows as the noise grows: the Gaussian filter moves from 3×3 to 5×5 to 7×7, and the mean filter reaches 5×5 at 0.10. The median stays at 3×3.
- **Butterworth on random noise.** The optimal cutoff falls as the noise grows:

  | Noise | Best D0 (weakest → strongest level) |
  |---|---|
  | Gaussian | 200 → 130 → 100 |
  | Speckle | 190 → 120 → 90 |
  | Salt & pepper | 120 → 80 → 60 |

  This has the same direction as the optimal DFT window on Week 5 s. 54 (120 → 84 → 64). The fixed cutoffs of the main experiment are below these optima, except that D0 = 60 is the best value for salt & pepper 0.10.
- **The weakest level benefits clearly from mild filtering.** At Gaussian σ = 10 the best Butterworth (D0 = 200) reaches MSE 60.2, against 93.5 for the noisy images. The best spatial setting (Gaussian 3×3, MSE 99.7) stays slightly above the noisy value, although its mean PSNR is slightly better (28.80 against 28.44 dB). The two averages differ because the mean MSE is dominated by the detailed photos that suffer most from blur, while PSNR is logarithmic.
- **Periodic noise, amplitudes 40 and 60.** The minima move to very strong smoothing: windows of 11–15 and D0 = 20–30. The Gaussian minimum sits at the edge of the sweep (15×15).
  - A likely explanation: a larger window averages over more of one stripe period, so it attenuates the stripes more, but it also blurs the image more. On a 384×512 photo the stripe period is about 13 px across the stripes, and the stripe frequency lies about 34 bins from the spectrum center.
  - The gain is far below that of the notch filter: at A = 40 the best curve point (Butterworth, D0 = 30) reaches MSE 506, against 709 for noisy.
  - At A = 40 and 60 the Butterworth curve is not monotonic (at A = 20 it falls steadily). After its minimum it rises to its highest point: D0 = 70–80 at A = 40 (MSE 804) and D0 = 100 at A = 60 (MSE 1576). A likely explanation is that at these cutoffs the stripe at ≈ 34 bins passes almost fully while the image is still blurred. Near the minimum the stripe is attenuated: at its frequency H = 0.38 at D0 = 30 (38 % of the stripe amplitude passes) and 0.11 at D0 = 20.
- **Periodic noise, amplitude 20.** The Butterworth minimum sits at the edge of the sweep (D0 = 250), and the curve is still falling there. Its MSE (191.9) is still above that of the noisy images (186.7), so within the tested range no lowpass setting helps.

### 4.3 Visual examples (example photo, middle noise level)

![Comparison grid, salt & pepper](../figures/grid_salt_pepper.png)

*Figure 6. Salt & pepper noise (amount 0.05): all nine filters on the example photo, PSNR / SSIM in the titles. median_3 removes the impulses (31.68 dB / 0.939). The linear filters smear them into gray blobs (Week 3.2 s. 52).*

![Comparison grid, periodic](../figures/grid_periodic.png)

*Figure 7. Periodic noise (A = 40). Only the notch filter removes the stripes (38.07 dB / 0.968, against 19.31 dB for the noisy image). butterworth_30 raises PSNR to 23.32 dB, but the stripes stay visible and the photo is badly blurred.*

<p><img src="../figures/spectrum_periodic.png" width="72%"></p>

*Figure 8. Spectrum `log(1+|F|)` (Week 4 s. 39) of the noisy image and of the notch output. The detected stripe spikes are circled; after the notch they have become dark holes.*

![Zoom, periodic](../figures/zoom_periodic.png)

*Figure 9. 96×96 zoom (Week 5 s. 35) on the roof edge, a balcony and the end of the rainbow: original, noisy, and the two best filters ranked by whole-image PSNR. The second filter, butterworth_30, scores 4 dB above the noisy image (23.32 against 19.31 dB), yet the stripes remain and the detail is gone. A higher PSNR does not by itself mean a repaired image.*

<p><img src="../figures/diff_periodic.png" width="85%"></p>

*Figure 10. Difference image `|original − notch|`, scaled to 0–255 (Week 2 s. 38, 41). The largest error is 31.0 gray levels. Faint diagonal stripes remain in dark regions and on the brightest buildings, but not in the middle of the sky (see Section 6).*

![Histograms, salt & pepper](../figures/hist_salt_pepper.png)

*Figure 11. R, G and B histograms (Week 3.1 s. 7, 10) on a log scale. The salt (255) and pepper (0) spikes of the noisy image disappear after median_3.*

The remaining figures (`grid_gaussian`, `grid_speckle`, `zoom_*`, `diff_*`) are in `figures/`. On this photo, which has a large smooth sky, gaussian_5 narrowly beats gaussian_3 by PSNR at the middle Gaussian level (28.65 against 28.59 dB) and at the middle speckle level (28.00 against 27.45 dB).

## 5. Hypothesis check

| | Hypothesis | Result |
|---|---|---|
| H1 | Salt & pepper → median | **Confirmed.** median_3 is best at every level, by both PSNR and SSIM. It degrades only slightly with more noise (28.20 → 27.38 dB), while the noisy image drops from 21.75 to 14.74 dB. |
| H2 | Gaussian noise → Gaussian or mean filter | **Confirmed for the Gaussian filter.** A Gaussian filter has the best mean PSNR at every level, but at σ = 10 the gain is only +0.36 dB. The mean filter never has the best mean. By SSIM, butterworth_60 is best at σ = 30. Speckle shows the same PSNR ranking, with a gain of only +0.03 dB at σ = 0.1. |
| H3 | Periodic → notch; spatial filters insufficient | **Confirmed.** The notch filter gains +13 to +16 dB over noisy. All other filters are worse than noisy at A = 20. At A = 40 three of them beat noisy by PSNR (butterworth_30 by +1.76 dB, mean_5 and gaussian_5 by at most +0.20 dB), and all three lower SSIM. |
| H4 | The best window/cutoff changes with the noise level | **Partly confirmed.** The best Butterworth D0 falls clearly with the noise level (Section 4.2). The best spatial window stays at 3×3 for Gaussian and speckle noise, grows for the linear filters on salt & pepper noise, and moves to heavy smoothing for periodic noise. |
| H5 | Every filter improves on noisy | **Refuted.** At Gaussian σ = 10 and speckle σ = 0.1, seven of the eight real filters (all except the notch, which does nothing here) lower the mean PSNR. Only gaussian_3 is above noisy, by +0.36 and +0.03 dB. Per photo, noisy beats all eight on 4 photos (Gaussian) and 3 photos (speckle). For periodic noise every non-notch filter is worse than noisy at A = 20. Averaged over all levels, butterworth_30 is below noisy for Gaussian and speckle noise, and it is the worst filter for both (≈ 22.6 dB). |

## 6. Discussion

- **Over-smoothing.** The main reason behind H5 is filter strength. After resizing to 512 px, each pixel carries dense detail (stone texture, trees, lights, lettering). At the weakest noise level the blur error of a 5×5 window, or of a Butterworth cutoff at D0 = 60 or 30, is larger than the noise it removes. For random noise the error curves put the best cutoff between D0 = 60 and 200, depending on the noise. They also show that a filter of the right strength helps even at the weakest noise level (Section 4.2).
- **The photo matters too.** At the strongest salt & pepper level, median_3 gains +18.1 dB on the aircraft wing but only +8.9 dB on New York at night. Smooth photos recover well; small lights and lettering are removed together with the noise.
- **Notch versus lowpass.** The notch filter removes only the few spectral bins that hold the periodic pattern. A lowpass filter has to remove all high frequencies, the image detail included. This explains the gap of about 10–18 dB between the notch and every other filter on periodic noise.
- **Residual stripes after the notch** (Figure 10). We measured these on the example photo at amplitude 40:
  - 5.2 % of the values in the noisy image are 0 or 255. The B channel is affected most (10.2 %, against 2.9 % for R and 2.6 % for G), because B is low on the yellow and orange buildings.
  - The root-mean-square error after the notch is 12.8 gray levels on these values and 1.3 on all others.
  - In the middle of the sky (R, G, B ≈ 135) nothing is clipped, and the residual standard deviation is at most 0.44.
  - Where a dark pixel would fall below 0 or a bright one rise above 255, clipping cuts off part of the sinusoid. This adds a DC shift and harmonics that a notch at the detected peaks cannot fully remove. The cause is therefore the [0, 255] clipping, not the notch filter itself.
- **Clipping also affects the noise level.** Gaussian σ = 10 should give MSE = σ² = 100 (28.13 dB, the Week 6 example). We measure a mean MSE of 93.5 (mean PSNR 28.44 dB), because noise beyond 0 and 255 is clipped away.

### 6.1 PSNR and SSIM disagreements

**Table 2.** Filters that move PSNR and SSIM in opposite directions relative to `noisy` (means over 8 photos; selection).

| Noise, level | Filter | ΔPSNR | ΔSSIM |
|---|---|---|---|
| Gaussian σ = 10 | gaussian_5 | −1.65 dB | +0.093 |
| Gaussian σ = 10 | median_3 | −1.22 dB | +0.079 |
| Gaussian σ = 10 | butterworth_60 | −2.91 dB | +0.054 |
| Speckle σ = 0.1 | gaussian_5 | −1.90 dB | +0.019 |
| Salt & pepper 0.02 | mean_5 | +2.31 dB | −0.036 |
| Periodic A = 40 | mean_5 | +0.20 dB | −0.116 |
| Periodic A = 60 | mean_5 | +1.20 dB | −0.084 |

- **Weak random noise.** Mild smoothing restores local structure, which SSIM rewards, but it costs pixel-wise accuracy at edges, which PSNR penalizes.
- **Periodic noise.** Heavy blur lowers the energy of the stripes, so PSNR rises slightly, but it also destroys structure, so SSIM falls.
- **The two metrics can pick different winners.** At Gaussian σ = 20, PSNR ranks gaussian_3 first and SSIM ranks gaussian_5 first. At σ = 30, PSNR ranks gaussian_5 first and SSIM ranks butterworth_60 first.
- **Conclusion.** Neither metric alone is enough to rank the filters. This matches Week 6 s. 6: PSNR measures pixel-level error, while SSIM evaluates local image patterns.

## 7. Limitations

- **Sample size.** There are only 8 photos, and the visual examples come from a single photo. The per-photo winners are consistent for salt & pepper and periodic noise, but not for Gaussian and speckle noise (Section 4.1), and the means carry no confidence intervals.
- **Synthetic noise.** The noise follows the slide models, not real camera noise. Periodic noise was tested at a single frequency and angle (⚠️).
- **⚠️ Imperfect reference.** The reference images may contain sensor noise and JPEG artifacts, especially the 2 night shots, and we do not know how the 4 Pinterest photos were processed. A filter that also removes this noise is penalized, not rewarded.
- **Untuned main settings.** The main-experiment settings were not tuned, by design. The better settings found by the error curves (for example D0 ≈ 100–200 for Gaussian noise) were not re-run as main-experiment filters.
- **Metric choice.** Only PSNR and SSIM were used, and neither fully reflects human perception.
- **Clipping.** Clipping to [0, 255] interacts with both the noise models and the notch filter (Section 6).
- **Color handling.** Color images were processed only per channel (Week 7 s. 32, approach 1). Vector-based or intensity-only processing was out of scope.

## 8. Conclusion

- **No single filter suits every noise.** The noise type has to be identified first.
- **Clear winners for two noise types.**
  - For salt & pepper noise, use a 3×3 median filter: +9.8 dB over noisy on average, and robust to the noise level.
  - For periodic noise, use a notch filter in the frequency domain: +15.0 dB on average. No spatial or lowpass filter comes close.
- **Gaussian and speckle noise.** A Gaussian filter is the best fixed setting: 3×3 at the medium level, and 3×3 or 5×5 at the strongest level. At the weakest level, 3×3 barely helps and every stronger setting lowers PSNR.
- **Strength matters as well as filter type.** At weak noise the useful settings are much milder than the 5×5 windows and D0 = 60 / 30 we fixed in advance. The best Butterworth cutoff falls as the noise grows, in line with Week 5 s. 54.
- **Metrics.** PSNR and SSIM disagree in several cells, so both should be reported.

## Appendix A. ⚠️ Items not taken from the slides

1. The name "notch" and the whole notch design. Peak detection: log spectrum minus a 15×15 median background, threshold 3.0, minimum radius 10, 5×5 local maximum. Butterworth notch of radius 3 and order 2. The input is returned unchanged when there are no peaks.
2. The notch threshold of 3.0 instead of 4.0 (4.0 missed a pattern on the `astronaut` test image: 3.92 < 4.0). The clean photos give 0 peaks. On three photos clipping harmonics are also detected (Section 3.2).
3. The Gaussian filter rule σ = 0.3·((size−1)·0.5−1)+0.8, with the kernel truncated to exactly size×size.
4. The Butterworth formula `1/(1+(D/D0)^(2n))` (textbook form; the slides show the curve and order-2 results).
5. The fixed filter settings: 3×3 / 5×5 windows and D0 = 60 / 30.
6. The noise levels, and the periodic pattern (24 cycles per axis, the same on all channels).
7. `np.rint` rounding and clipping to `uint8` after noise and after every filter.
8. Seeding with `default_rng([2026, image_idx, noise_idx, level_idx])`.
9. MSE on the y axis of the error curves.
10. SciPy's median in the error-curve sweep (proven identical to our own median).
11. The Butterworth sweep extended to D0 = 250, because the minima sat at the old edge of 150.
12. The reference is the photo file as we have it (4 from the group, 4 from Pinterest). It may contain sensor noise, especially the 2 night shots.
13. The mirror variant without edge repetition (`mode="mirror"`).
14. SSIM library details: a 7×7 uniform window, C1 = (0.01·255)², C2 = (0.03·255)², and the mean over channels.
15. LANCZOS resampling for the resize to 512 px.
16. The Gaussian distribution N(0, σ²) of the speckle factor (the slide only says the pixel values are multiplied by random noise).

## Appendix B. Reproduction

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py      # results/*.csv and figures/*.png (several minutes)
.venv/bin/pytest                 # test suite
```
