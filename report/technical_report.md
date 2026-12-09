# Technical Report — Concrete Crack Segmentation

**Course:** CSE281 Digital Image Processing  
**Institution:** Alamein International University  
**Dataset:** Concrete Crack Segmentation, Çağlar Fırat Özgenel, Mendeley Data  
**DOI:** https://doi.org/10.17632/jwsn7tfbrp.1

> This is the editable report source. Export it to PDF after inserting the actual figures exported from the notebooks and confirming the contribution details with the team. No unrecorded measurements or invented visual observations are included here.

## Abstract

This project investigates pixel-level crack segmentation in real concrete photographs using classical digital image processing. The system produces binary crack masks and estimates the fraction of image pixels classified as cracks. The dataset contains 445 matched image/mask pairs, split into 311 development images and 134 held-out test images. Three processing pipelines, two baselines, parameter sweeps and four ablations were evaluated. Pipeline B with a median-filter kernel of 7 was selected using development IoU (0.212346) and evaluated once on the held-out test set, obtaining mean IoU 0.194552 (standard deviation 0.097079). Test precision was 0.218888 and recall was 0.707136, showing that the selected method detects many crack pixels but also produces many false positives.

## 1. Problem formulation

The task is to identify pixels belonging to cracks in concrete-surface photographs. For each image, the output is a binary mask where 1 represents a predicted crack pixel and 0 represents background. Crack area is reported as the number of positive pixels and as a percentage of the image.

The main error costs are different: false negatives omit real crack regions, while false positives incorrectly mark concrete texture or other surface details as cracks. IoU is used as the primary metric because it penalizes both error types through the intersection and union of the predicted and reference masks.

## 2. Dataset and preparation

The project uses the public Concrete Crack Segmentation dataset by Çağlar Fırat Özgenel (Mendeley Data, DOI 10.17632/jwsn7tfbrp.1). The dataset provides concrete photographs and corresponding binary masks. The project split manifests contain 311 development pairs and 134 test pairs (445 total).

The loader reads RGB images and grayscale masks, converts images to grayscale for processing, and converts masks to binary values. When the longest image side exceeds 1024 pixels, image resizing uses area interpolation and mask resizing uses nearest-neighbour interpolation to preserve labels. The same loader and fixed split manifests must be used when reproducing the reported values.

## 3. Metrics

For binary crack masks:

- IoU = TP / (TP + FP + FN).
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).

MSE and PSNR are used to quantify restoration quality against a clean reference in controlled noise experiments. Processing time is measured per image. The IoU implementation treats two empty masks as a perfect match; this convention should be retained consistently.

## 4. Baselines

The development baseline results are:

| Baseline | Mean IoU | Std. IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Fixed global threshold, T=127 | 0.447207 | 0.181969 | 0.727091 | 0.602065 |
| Otsu threshold + 3×3 opening | 0.062788 | 0.135047 | 0.082468 | 0.872768 |

The fixed threshold is the stronger of these two baselines on the development split. Otsu followed by opening has high recall but very low precision, which is consistent with excessive foreground detection. The global threshold result is an important reference point and should not be omitted simply because the later pipeline has more stages.

## 5. Pipeline design

### Pipeline A
Contrast stretching followed by Otsu thresholding.

### Pipeline B
Contrast stretching, median filtering, adaptive Gaussian thresholding, and union with a Sobel-derived edge mask.

### Pipeline C
Contrast stretching, optional histogram equalization, optional Gaussian smoothing, optional frequency-domain filtering, adaptive thresholding, and optional morphological opening/closing, hole filling and connected-component size filtering.

All methods use classical image-processing operations; no trained model is used.

## 6. Development experiments and ablations

The development comparison across 311 images:

| Pipeline | Mean IoU | Std. IoU | Precision | Recall | Mean time (s/image) |
|---|---:|---:|---:|---:|---:|
| A | 0.069071 | 0.138494 | 0.093543 | 0.847516 | 0.002423 |
| B, median kernel 5 | 0.143058 | 0.069878 | 0.154210 | 0.741270 | 0.040346 |
| C, cutoff 35 | 0.084172 | 0.048272 | 0.089434 | 0.642584 | 0.295121 |

The one-factor-at-a-time experiments include median kernel sizes 3, 5 and 7; frequency cutoffs 20, 35 and 50; global, Otsu and adaptive threshold methods; and morphology sizes 3, 5 and 7 with rectangular and elliptical structuring elements.

Four Pipeline C ablations remove one stage at a time:

| Ablation | Mean development IoU |
|---|---:|
| Without histogram equalization | 0.465223 |
| Without smoothing | 0.081230 |
| Without frequency filtering | 0.041093 |
| Without morphology | 0.081093 |

The large score for the no-equalization ablation is evidence that equalization harms this particular Pipeline C configuration. It is not the selected final method: the recorded candidate ranking selected Pipeline B with a median kernel of 7 (mean development IoU 0.212346). This distinction is important because the ablation is not a direct candidate comparison with all Pipeline B settings.

## 7. Final configuration and held-out test result

The final selection was made from development experiments only: Pipeline B, median-filter kernel 7. The held-out test set contains 134 images. The recorded one-time test result is:

| Metric | Result |
|---|---:|
| Mean IoU | 0.194552 |
| Sample standard deviation of IoU | 0.097079 |
| Best IoU | 0.505781 — 295.jpg |
| Worst IoU | 0.020183 — 032.jpg |
| Mean precision | 0.218888 |
| Mean recall | 0.707136 |
| Mean time per image | 0.065874 s |

The test result is lower than the development selection score. Precision is substantially lower than recall, indicating that the method marks many non-crack pixels as foreground. This limitation must be discussed openly.

## 8. Failure analysis

The Phase 3 notebook ranks the 20 lowest-IoU test images and displays the input, ground-truth mask and prediction for visual inspection. The five lowest-IoU cases in the saved output include 032.jpg (0.020183), 031.jpg (0.020848), 027.jpg (0.023054), 018.jpg (0.027354) and 025.jpg (0.030057).

The aggregate metrics support one clear failure symptom: false-positive crack pixels are common (low precision with higher recall). Pipeline B's adaptive threshold and Sobel-edge union are the likely locations where concrete texture and surface boundaries can enter the predicted foreground. This is a hypothesis based on the operation sequence and aggregate metrics, not a verified visual category label. The report must pair each proposed category with the actual exported worst-case images and stage-by-stage outputs before final PDF submission.

A concrete next experiment is to evaluate a stricter edge-union rule or restrict Sobel edges to pixels supported by the adaptive mask, using development data only. Any such change must be recorded as a new experiment; it must not be retroactively applied to the already evaluated test set.

## 9. NumPy verification and hand-worked examples

The Phase 3 evidence includes a 3×3 mean-filter example and a global-threshold example. Both NumPy outputs matched their OpenCV references exactly in the recorded checks (maximum absolute difference 0). The worked calculations are in `experiments/hand_worked_examples_phase3.md`; the verification table is `experiments/numpy_verification_phase3.csv`.

## 10. Reproducibility and runtime

The modular implementation is in `src/`, with dependencies listed in `requirements.txt`. The saved final settings are in `configs/final_config.json`. The command-line entry point is `python -m src.run_pipeline`. The Phase 3 notebook is the experiment runner and writes detailed per-image CSVs and visualizations to the configured experiment directory.

The measured mean test processing time is 0.065874 seconds per image on the recorded runtime. Runtime depends on hardware and image dimensions; report the environment used for the final run. The notebook should be used to export stage-level timing and controlled-noise results for the final report.

## 11. Conclusion

The project demonstrates three modular classical pipelines, baseline comparisons, parameter sweeps, four ablations, NumPy/library verification and a held-out test evaluation. Pipeline B with median kernel 7 is the selected configuration under the recorded development comparison. Its test IoU is modest and its precision is low, so false-positive suppression remains the most important improvement direction. The project results should be presented as an honest experimental study rather than as a fully solved crack-detection system.

## References

1. Çağlar Fırat Özgenel, *Concrete Crack Segmentation Dataset*, Mendeley Data, https://doi.org/10.17632/jwsn7tfbrp.1.
2. Alamein International University, Faculty of Computer Science & Engineering, *CSE281 Digital Image Processing — Course Project Specification*.
3. OpenCV documentation, https://docs.opencv.org/.
4. NumPy documentation, https://numpy.org/doc/.
