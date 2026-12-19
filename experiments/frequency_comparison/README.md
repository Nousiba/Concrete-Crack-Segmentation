# Frequency-domain filter comparison (report appendix, pages 12-14)

The three appendix pages "Frequency-domain filter comparison", "Response-matched Gaussian check" and "Spectrum, blur and ringing" were produced by the two scripts in this folder. This folder holds the scripts, the result tables they wrote, and the derived figures. The dataset images are not distributed here.

## Run environment

Python 3.10.12, NumPy 2.2.6, opencv-python-headless 5.1.0.95 (cv2 5.1.0). Timings depend on hardware and system load, so compare the relative values, not the absolute milliseconds.

## Data

The 311 filenames in the `image` column of the root `development_set.csv`, with the matching JPEGs from the top-level `rgb/` folder of the dataset. No masks and no noise-corrupted inputs are used. Do not use the nested `rgb/BW` copy. See [data/README.md](../../data/README.md) for the dataset source and layout.

## Commands

From the repository root, with the dataset images in `IMAGES_DIR`:

```bash
python experiments/frequency_comparison/cse281_frequency_repro.py \
    --repo . --images-dir IMAGES_DIR --output-dir OUT_DIR --visual-image 093.jpg
python experiments/frequency_comparison/cse281_matched_gaussian_check.py \
    --repo . --images-dir IMAGES_DIR --output-dir MATCHED_OUT_DIR
```

Add `--limit-images 3` to either script to smoke-test the code path on a few images before running the full split. The first script writes the 12-row summary, the per-image results and the spectrum figure; the second writes the matched-Gaussian summary and its per-image results.

## What the two analyses are

- **12-configuration benchmark.** Ideal, Butterworth (order 2) and Gaussian low-pass filters at D0 = 15, 35 and 60 FFT bins, using the masks in `src/frequency.py`, plus the spatial mean, Gaussian (k = 3, sigma = 1) and median (k = 3) filters from `src/restoration.py` with reflected borders. Each output is compared with its own clean input.
- **Response-matched Gaussian pair at D0 = 35.** A spatial Gaussian with sigma = size / (2 * pi * D0), truncated at 4 sigma and applied with wrap padding so that it shares the DFT's periodic boundary assumption.

## Files

| File | Contents |
|---|---|
| `cse281_frequency_repro.py` | The 12-configuration benchmark. |
| `cse281_matched_gaussian_check.py` | The response-matched Gaussian pair. |
| `cse281_frequency_comparison_summary.csv` | 12 rows, one per configuration, 311 images each. |
| `cse281_frequency_comparison_per_image.csv` | 3,732 rows, one per configuration and image. |
| `matched_gaussian_summary.csv` | The matched pair, with the transfer-response errors. |
| `matched_gaussian_per_image.csv` | Per-image rows for the matched pair. |
| `figures/` | Derived plots only: transfer response, ring profile, ringing diagnostic strip, spectrum before and after. No raw dataset JPEGs. |

## What the numbers do and do not show

- The 3x3 spatial kernels are not matched in blur strength to any frequency cutoff. The 12-row table compares settings, not equivalent filters.
- Only the Gaussian at D0 = 35 has a response-matched spatial counterpart. Ideal and Butterworth have none, and D0 = 15 and 60 were not matched.
- The inputs are clean, so MSE and PSNR measure distortion from the original, not denoising quality.
- No frequency-versus-spatial comparison under injected noise was run.
- The appendix is therefore a partial answer to Section 3.4 of the course specification, and it says so. It makes no full-compliance claim, and the report's Section VI D0/IoU sweep and Section VII.E controlled-noise study remain separate results.

## Provenance and internal consistency

- The comparison run used commit `2fa97364103580366fb2e34fc9f2f1cf0690647a`. `src/frequency.py`, `src/restoration.py` and `development_set.csv` are byte-identical at the tagged commit; SHA-256: `118139463e114d855feecfcfbb741c0d21378bb4e945120ce96354bc87847514`, `d6ef4319196b41473ff4a7fa0c627fa9257c3b0269c0a95d3c32f89a0376f97b` and `713725aa3a3fff906986cb178c50779a39d6bb1c296f34ca992b010e5208e679`.
- The summary tables recompute exactly from the per-image CSV: 12 rows, 311 images each, no mismatch at the published precision.
