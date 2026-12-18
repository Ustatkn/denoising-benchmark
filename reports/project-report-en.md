# Which Filter for Which Noise? A Denoising Benchmark on Our Own RGB Photos

SEC 401.1 Basic Methods and Principles in Image Processing (ALKÜ) · Project Final Report

**Abstract.** We added the four noise models from the lectures (Gaussian, salt & pepper, speckle, periodic) to 8 of our own smartphone photos, each at three strengths. We then removed the noise with nine fixed filter settings from the lectures: mean, Gaussian and median filters (3×3 and 5×5), a Butterworth lowpass filter (D0 = 60 and 30) and our own notch reject filter. Every result was scored against the clean photo with PSNR and SSIM, which gives 960 measurements. A second experiment sweeps the filter strength and records the MSE. The median filter is clearly best for salt & pepper noise (26.2 dB on average, against 17.9 dB for the noisy image), and the notch filter is clearly best for periodic noise (+13.7 dB on average). For Gaussian and speckle noise the 3×3 Gaussian filter is best at medium and strong noise. At the weakest level, however, no filter improves PSNR. The error curves show why: on our 512-pixel photos, the 5×5 windows and the fixed Butterworth cutoffs smooth far too much, and at the weakest level even a 3×3 window does. There only a mild Butterworth lowpass (D0 ≈ 220) beats the noisy image.

Slide references are given as "Week N s. M". Items marked **⚠️** are not from the slides: they are our own design choices or library details. They are collected in Appendix A.

## 1. Problem and research question

The lectures introduce several noise models (Week 3.2 s. 47–50, Week 4 s. 5) and several smoothing filters in the spatial domain (Week 3.2) and in the frequency domain (Week 5). The slides also suggest which filter suits which noise: a median for salt & pepper noise (Week 3.2 s. 52, 55–57), and frequency-domain filtering for periodic noise (Week 3.2 s. 50). This project tests these statements quantitatively on our own data.

> **Research question:** Which filter gives the best result for which noise type and at which noise level?

Hypotheses, stated before the run:

- **H1.** For salt & pepper noise, a median filter is best (Week 3.2 s. 52, 57).
- **H2.** For Gaussian noise, a Gaussian or mean filter is best (Week 3.2 s. 50, Week 5 s. 55).
- **H3.** For periodic noise, the notch filter is best, and spatial filters are not enough (Week 3.2 s. 50, Week 4 s. 5).
- **H4.** The best window size or cutoff changes with the noise level (Week 5 s. 54–55).
- **H5.** Every filter improves on the noisy image, i.e. `noisy` has the lowest score or close to it (sanity check of the plan).

## 2. Data

- **Photos.** 8 photos taken by the group with a smartphone, including nature scenes. They are not published, because most of them contain GPS metadata.
- **Preprocessing** (`src/images.py`).
  - The EXIF orientation is applied first.
  - The image is then resized so that the long side is 512 px, keeping the aspect ratio (⚠️ LANCZOS resampling).
  - The result is stored as `uint8` RGB.
- **Reference.** The resized photo is the clean reference of the experiment. ⚠️ It is not noise-free: it is the phone's processed output, with the phone's own sensor noise and JPEG artifacts. Three of the eight photos are night shots, with visibly higher sensor noise. The experiment therefore measures how well a filter undoes *the noise we added*.
- **Example photo.** All example figures use one photo: a mountain landscape with no people, 384×512 px (W×H, portrait; all 8 photos have this size). Heatmaps and error curves are averages over all 8 photos.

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
  - On 3 of the 8 photos (the three darkest) it also finds a second harmonic at (48, 48) and (−48, −48), which clipping creates: at A = 60 on all three, and at A = 40 on one of them. It never appears on the example photo.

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
- **Reproducibility.** `run_all.py` produces both CSV files and all 26 figures in about 6.5 minutes.

## 4. Results

### 4.1 Main experiment

<p><img src="../figures/heatmap_psnr_gaussian.png" width="49%"> <img src="../figures/heatmap_psnr_salt_pepper.png" width="49%"><br><img src="../figures/heatmap_psnr_speckle.png" width="49%"> <img src="../figures/heatmap_psnr_periodic.png" width="49%"></p>

*Figure 1. Mean PSNR over the 8 photos (rows: filters, columns: noise levels). The best value per column is bold. The `noisy` row competes too and wins ties.*

<p><img src="../figures/heatmap_ssim_gaussian.png" width="49%"> <img src="../figures/heatmap_ssim_salt_pepper.png" width="49%"><br><img src="../figures/heatmap_ssim_speckle.png" width="49%"> <img src="../figures/heatmap_ssim_periodic.png" width="49%"></p>

*Figure 2. Mean SSIM over the 8 photos, same layout as Figure 1.*

**Table 1.** Best setting per cell (mean over 8 photos; PSNR in dB / SSIM). For the three random noises `notch` is left out, because it equals `noisy` there.

| Noise | Level | noisy | Best by PSNR | Best by SSIM |
|---|---|---|---|---|
| Gaussian | σ = 10 | 28.38 / 0.745 | **noisy** 28.38 | gaussian_3 0.833 |
| Gaussian | σ = 20 | 22.61 / 0.535 | gaussian_3 25.94 | gaussian_3 0.718 |
| Gaussian | σ = 30 | 19.33 / 0.409 | gaussian_3 24.35 | gaussian_5 0.636 |
| Salt & pepper | 0.02 | 21.58 / 0.712 | median_3 26.51 | median_3 0.860 |
| Salt & pepper | 0.05 | 17.62 / 0.478 | median_3 26.25 | median_3 0.855 |
| Salt & pepper | 0.10 | 14.60 / 0.301 | median_3 25.73 | median_3 0.845 |
| Speckle | σ = 0.1 | 28.71 / 0.844 | **noisy** 28.71 | gaussian_3 0.856 |
| Speckle | σ = 0.2 | 22.92 / 0.711 | gaussian_3 25.99 | gaussian_3 0.791 |
| Speckle | σ = 0.3 | 19.62 / 0.603 | gaussian_3 24.48 | gaussian_3 0.734 |
| Periodic | A = 20 | 25.38 / 0.690 | notch 40.63 | notch 0.963 |
| Periodic | A = 40 | 19.66 / 0.465 | notch 33.29 | notch 0.909 |
| Periodic | A = 60 | 16.40 / 0.332 | notch 28.46 | notch 0.840 |

- **The winners hold for individual photos, not only for the means.**
  - median_3 has the best PSNR in 23 of the 24 salt & pepper cells (8 photos × 3 levels).
  - notch is best in all 24 periodic cells.
  - gaussian_3 is best in all 8 photos for both Gaussian σ = 20 and speckle σ = 0.2.
- **Speckle behaves almost like Gaussian noise here.** Its error is σ·I, and the photos have a root-mean-square brightness of about 100. So speckle σ = 0.1 gives nearly the same noisy MSE as Gaussian σ = 10 (96.0 and 94.4).
- **Notch on the three random noises.** It is byte-identical to `noisy` in all 72 cells, because the detector finds no peaks.

### 4.2 Error curves

![Error curve, Gaussian noise](../figures/error_curve_gaussian.png)

*Figure 3. MSE against filter strength for Gaussian noise (mean over 8 photos, ★ = minimum). Top: window size. Bottom: Butterworth D0.*

![Error curve, salt & pepper noise](../figures/error_curve_salt_pepper.png)

*Figure 4. Error curves for salt & pepper noise.*

![Error curve, periodic noise](../figures/error_curve_periodic.png)

*Figure 5. Error curves for periodic noise. The speckle curves (`figures/error_curve_speckle.png`) are nearly identical to Figure 3.*

- **Spatial filters on random noise.** For all three random noises, every spatial curve has its minimum at the smallest window, 3×3. The one exception is the Gaussian filter at salt & pepper 0.10, with its minimum at 5×5.
- **Butterworth on random noise.** The optimal cutoff falls as the noise grows:

  | Noise | Best D0 (weakest → strongest level) |
  |---|---|
  | Gaussian | 220 → 150 → 110 |
  | Speckle | 210 → 150 → 110 |
  | Salt & pepper | 130 → 100 → 80 |

  This has the same direction as the optimal DFT window on Week 5 s. 54 (120 → 84 → 64). The fixed D0 = 60 and 30 of the main experiment are far below all of these optima.
- **The weakest level still benefits from mild filtering.** At Gaussian σ = 10 the best Butterworth (D0 = 220) reaches MSE 64.3, against 94.4 for the noisy images. The best spatial setting (Gaussian 3×3, MSE 124.1) stays above the noisy value.
- **Periodic noise, amplitudes 40 and 60.** The minima move to very strong smoothing: windows of 9–15 and D0 = 20–30.
  - A likely explanation: a larger window averages over more of one stripe period, so it attenuates the stripes more, but it also blurs the image more. The stripe period is about 13 px across the stripes (16 px along a row, 21.3 px along a column; a square box window cancels this pattern completely only at 16 px). The stripe frequency lies about 34 bins from the spectrum center.
  - Even so, the gain is small: at A = 40 the best curve point reaches MSE 685, against 704 for noisy.
  - At A = 40 and 60 the Butterworth curve is not monotonic (at A = 20 it falls steadily). After its minimum it rises to a local maximum: D0 = 60–70 at A = 40 (MSE 882) and D0 = 80–90 at A = 60 (MSE 1589). At A = 60 this is the highest point of the curve; at A = 40 the highest point is D0 = 10 (MSE 1061). A likely explanation is that at these cutoffs the stripe at ≈ 34 bins passes almost fully while the image is still blurred. Near the minimum the stripe is attenuated: at its frequency H = 0.38 at D0 = 30 (38 % of the stripe amplitude passes) and 0.11 at D0 = 20.
- **Periodic noise, amplitude 20.** The Butterworth minimum sits at the edge of the sweep (D0 = 250), and the curve is still falling there. Its MSE (196.3) is still above that of the noisy images (188.7). At this level less filtering is better: the best lowpass setting is no lowpass at all.

### 4.3 Visual examples (example photo, middle noise level)

![Comparison grid, salt & pepper](../figures/grid_salt_pepper.png)

*Figure 6. Salt & pepper noise (amount 0.05): all nine filters on the example photo, PSNR / SSIM in the titles. median_3 removes the impulses (24.17 dB / 0.831). The linear filters smear them into gray blobs (Week 3.2 s. 52).*

![Comparison grid, periodic](../figures/grid_periodic.png)

*Figure 7. Periodic noise (A = 40). Only the notch filter removes the stripes (32.66 dB / 0.888). Every other filter scores below the noisy image (19.62 dB).*

<p><img src="../figures/spectrum_periodic.png" width="72%"></p>

*Figure 8. Spectrum `log(1+|F|)` (Week 4 s. 39) of the noisy image and of the notch output. The detected stripe spikes are circled; after the notch they have become dark holes.*

![Zoom, periodic](../figures/zoom_periodic.png)

*Figure 9. 96×96 zoom (Week 5 s. 35): original, noisy, and the two best filters ranked by whole-image PSNR. The second panel, gaussian_3 at 19.16 dB, is below the noisy image itself (19.62 dB). `noisy` is not a candidate in this ranking, and for periodic noise every filter except the notch is worse than doing nothing.*

<p><img src="../figures/diff_periodic.png" width="85%"></p>

*Figure 10. Difference image `|original − notch|`, scaled to 0–255 (Week 2 s. 38, 41). The largest error is 40.3 gray levels. Faint diagonal stripes remain in the sky and in dark regions (see Section 6).*

![Histograms, salt & pepper](../figures/hist_salt_pepper.png)

*Figure 11. R, G and B histograms (Week 3.1 s. 7, 10) on a log scale. The salt (255) and pepper (0) spikes of the noisy image disappear after median_3.*

The remaining figures (`grid_gaussian`, `grid_speckle`, `zoom_*`, `diff_*`) are in `figures/`. They show the same pattern: gaussian_3 is best at the middle Gaussian and speckle levels, and both 5×5 windows and Butterworth visibly blur the photo.

## 5. Hypothesis check

| | Hypothesis | Result |
|---|---|---|
| H1 | Salt & pepper → median | **Confirmed.** median_3 is best at every level, by both PSNR and SSIM. It degrades only slightly with more noise (26.51 → 25.73 dB), while the noisy image drops from 21.58 to 14.60 dB. |
| H2 | Gaussian noise → Gaussian or mean filter | **Confirmed for σ = 20 and 30** (gaussian_3 by PSNR; gaussian_5 by SSIM at σ = 30). The mean filter never wins. At σ = 10 no filter improves PSNR (see H5). Speckle shows the same result. |
| H3 | Periodic → notch; spatial filters insufficient | **Confirmed.** The notch filter gains +12 to +15 dB over noisy. All other filters are worse than noisy at A = 20. At A = 40 only butterworth_30 beats noisy (+0.33 dB), and it lowers SSIM. |
| H4 | The best window/cutoff changes with the noise level | **Partly confirmed.** The best Butterworth D0 falls clearly with the noise level (Section 4.2). The best spatial window stays at 3×3 for the random noises (one exception), and moves to heavy smoothing only for periodic noise. |
| H5 | Every filter improves on noisy | **Refuted.** At Gaussian σ = 10 and speckle σ = 0.1, the noisy image has the highest mean PSNR; per photo, noisy beats all eight real filters in 6 of 8 photos. For periodic noise every non-notch filter is worse than noisy at A = 20. Averaged over all levels, mean_5, median_5, butterworth_60 and butterworth_30 are below noisy for Gaussian and speckle noise. butterworth_30 is the worst filter for both (≈ 20.8 dB). |

## 6. Discussion

- **Over-smoothing.** The main reason behind H5 is filter strength. After resizing to 512 px, each pixel of our photos carries dense detail (rock texture, trees, snow edges). The blur error of a 5×5 window, or of a Butterworth cutoff at D0 = 60 or 30, is then larger than the noise it removes. The error curves locate the useful range: 3×3 windows, and D0 between 80 and 220. They also show that a filter of the right strength helps even at the weakest noise level (Section 4.2).
- **Notch versus lowpass.** The notch filter removes only the few spectral bins that hold the periodic pattern. A lowpass filter has to remove all high frequencies, the image detail included. This explains the gap of 9–17 dB (more than 9 dB at every level) between the notch and every other filter on periodic noise.
- **Residual stripes after the notch** (Figure 10). We measured these on the example photo at amplitude 40:
  - In the sky, the residual standard deviation is 0.4 in the G and B channels but 7.2 in the R channel.
  - 20.6 % of the R values of the noisy image are 0 or 255.
  - The clean sky has R ≈ 0.7, so the negative half of the sinusoid is clipped at 0. Clipping half-rectifies the stripe, which adds a DC shift and harmonics that a notch at the detected peaks cannot fully remove.
  - The cause is therefore the [0, 255] clipping, not the notch filter itself.
- **Clipping also affects the noise level.** Gaussian σ = 10 should give MSE = σ² = 100 (28.13 dB, the Week 6 example). We measure MSE 94.4 (28.38 dB), because noise beyond 0 and 255 is clipped away.

### 6.1 PSNR and SSIM disagreements

**Table 2.** Filters that move PSNR and SSIM in opposite directions relative to `noisy` (means over 8 photos; selection).

| Noise, level | Filter | ΔPSNR | ΔSSIM |
|---|---|---|---|
| Gaussian σ = 10 | gaussian_3 | −1.03 dB | +0.088 |
| Gaussian σ = 10 | median_3 | −2.42 dB | +0.038 |
| Gaussian σ = 20 | mean_5 | −0.24 dB | +0.071 |
| Speckle σ = 0.1 | gaussian_3 | −1.35 dB | +0.012 |
| Salt & pepper 0.02 | mean_5 | +0.76 dB | −0.097 |
| Periodic A = 40 | butterworth_30 | +0.33 dB | −0.096 |
| Periodic A = 60 | butterworth_30 | +2.68 dB | −0.043 |

- **Weak random noise.** Mild smoothing restores local structure, which SSIM rewards, but it costs pixel-wise accuracy at edges, which PSNR penalizes.
- **Periodic noise.** Heavy blur lowers the energy of the stripes, so PSNR rises slightly, but it also destroys structure, so SSIM falls.
- **The two metrics can pick different winners.** At Gaussian σ = 10, PSNR ranks noisy first and SSIM ranks gaussian_3 first. At σ = 30, PSNR ranks gaussian_3 first and SSIM ranks gaussian_5 first.
- **Conclusion.** Neither metric alone is enough to rank the filters. This matches Week 6 s. 6: PSNR measures pixel-level error, while SSIM evaluates local image patterns.

## 7. Limitations

- **Sample size.** There are only 8 photos, and the visual examples come from a single photo. The per-photo winners are consistent (Section 4.1), but the means carry no confidence intervals.
- **Synthetic noise.** The noise follows the slide models, not real camera noise. Periodic noise was tested at a single frequency and angle (⚠️).
- **⚠️ Imperfect reference.** The reference images contain the phone's own noise and JPEG artifacts, which are stronger in the 3 night shots. A filter that also removes the phone's noise is penalized, not rewarded.
- **Untuned main settings.** The main-experiment settings were not tuned, by design. The better settings found by the error curves (for example D0 ≈ 100–220) were not re-run as main-experiment filters.
- **Metric choice.** Only PSNR and SSIM were used, and neither fully reflects human perception.
- **Clipping.** Clipping to [0, 255] interacts with both the noise models and the notch filter (Section 6).
- **Color handling.** Color images were processed only per channel (Week 7 s. 32, approach 1). Vector-based or intensity-only processing was out of scope.

## 8. Conclusion

- **Clear winners for two noise types.**
  - For salt & pepper noise, use a 3×3 median filter: +8.2 dB over noisy on average, and robust to the noise level.
  - For periodic noise, use a notch filter in the frequency domain: +13.7 dB on average. No spatial or lowpass filter comes close.
- **Gaussian and speckle noise.** The 3×3 Gaussian filter is the best fixed setting from σ = 20 (speckle σ = 0.2) upwards. At the weakest level, every fixed setting in the experiment lowers PSNR.
- **Strength matters more than filter type.** On detailed 512-px photos, the useful settings are much milder than the 5×5 windows and D0 = 60 / 30 we fixed in advance. The best Butterworth cutoff falls as the noise grows, as predicted on Week 5 s. 54.
- **Metrics.** PSNR and SSIM disagree in several cells, so both should be reported.

## Appendix A. ⚠️ Items not taken from the slides

1. The name "notch" and the whole notch design. Peak detection: log spectrum minus a 15×15 median background, threshold 3.0, minimum radius 10, 5×5 local maximum. Butterworth notch of radius 3 and order 2. The input is returned unchanged when there are no peaks.
2. The notch threshold of 3.0 instead of 4.0 (4.0 missed a pattern on the `astronaut` test image: 3.92 < 4.0). The clean photos give 0 peaks. On the three darkest photos (at A = 60; on one of them also at A = 40) a clipping harmonic at (48, 48) and (−48, −48) is also detected.
3. The Gaussian filter rule σ = 0.3·((size−1)·0.5−1)+0.8, with the kernel truncated to exactly size×size.
4. The Butterworth formula `1/(1+(D/D0)^(2n))` (textbook form; the slides show the curve and order-2 results).
5. The fixed filter settings: 3×3 / 5×5 windows and D0 = 60 / 30.
6. The noise levels, and the periodic pattern (24 cycles per axis, the same on all channels).
7. `np.rint` rounding and clipping to `uint8` after noise and after every filter.
8. Seeding with `default_rng([2026, image_idx, noise_idx, level_idx])`.
9. MSE on the y axis of the error curves.
10. SciPy's median in the error-curve sweep (proven identical to our own median).
11. The Butterworth sweep extended to D0 = 250, because the minima sat at the old edge of 150.
12. The reference is the phone's output and contains sensor noise (3 night shots).
13. The mirror variant without edge repetition (`mode="mirror"`).
14. SSIM library details: a 7×7 uniform window, C1 = (0.01·255)², C2 = (0.03·255)², and the mean over channels.
15. LANCZOS resampling for the resize to 512 px.
16. The Gaussian distribution N(0, σ²) of the speckle factor (the slide only says the pixel values are multiplied by random noise).

## Appendix B. Reproduction

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py      # results/*.csv and figures/*.png (about 6.5 min)
.venv/bin/pytest                 # test suite
```
