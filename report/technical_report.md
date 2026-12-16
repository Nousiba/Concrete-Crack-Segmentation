# Technical Report — Concrete Crack Segmentation

**Course:** CSE281 Digital Image Processing  
**Institution:** Alamein International University, Faculty of Computer Science & Engineering  
**Dataset:** Concrete Crack Segmentation, Çağlar Fırat Özgenel, Mendeley Data  
**DOI:** https://doi.org/10.17632/jwsn7tfbrp.1

## Abstract

This project investigates pixel-level crack segmentation in real concrete photographs using classical digital image processing. The system produces binary crack masks and estimates the fraction of image pixels classified as cracks. The dataset contains 445 matched image/mask pairs, split into 311 development images and 134 held-out test images. Three processing pipelines, two baselines, parameter sweeps and four ablations were implemented. Among the three end-to-end pipelines, Pipeline B with a median-filter kernel of 7 was selected using development IoU (0.212346) and evaluated on the held-out test set, obtaining mean IoU 0.194552 (sample standard deviation 0.097079). Test precision was 0.218888 and recall was 0.707136, showing that the selected pipeline detects many crack pixels but also produces many false positives. Importantly, the fixed global-threshold baseline scored 0.378255 on development data and 0.389072 on the held-out test set, roughly double the selected multi-stage pipeline on both splits. This result is retained as a central limitation rather than hidden.

## 1. Introduction and problem statement

Concrete cracks can indicate deterioration and may require inspection by qualified civil or structural engineers. The image-processing task in this project is narrower: given a concrete-surface photograph, classify each pixel as crack or background, produce a binary mask, and calculate the number and percentage of pixels marked as cracks.

False negatives omit real crack pixels and may cause a crack to be overlooked. False positives mark concrete texture, shadows or other surface details as cracks and may lead to unnecessary inspection effort. These different error costs motivate reporting IoU together with precision and recall rather than relying on a visually appealing output image alone.

The project is an experimental image-processing prototype. It is not a structural-safety assessment tool and does not replace inspection by a qualified professional.

## 2. Dataset and preparation

The project uses the public Concrete Crack Segmentation dataset by Çağlar Fırat Özgenel (Mendeley Data, DOI 10.17632/jwsn7tfbrp.1). The repository records 445 matched concrete photographs and binary masks. The fixed manifests contain 311 development pairs and 134 test pairs.

The loader reads RGB images and grayscale masks, converts the images to grayscale for processing, and converts masks to binary values. When the longest image side exceeds 1024 pixels, image resizing uses area interpolation and mask resizing uses nearest-neighbour interpolation to preserve labels. The same loader and split manifests must be used to reproduce the reported values. The raw dataset is not stored in GitHub; its expected folder layout is documented in `data/README.md`.

**Figure 1 — Dataset examples.** Development examples 011.jpg and 017.jpg (1024×768 and 768×1024): RGB input, grayscale used by the pipeline, and the ground-truth mask. The crack occupies a very small fraction of the image and is only slightly darker than the surrounding surface.

## 3. Image analysis and metrics

The dataset presents low-contrast cracks, uneven illumination, thin and irregular crack structures, and textured concrete backgrounds. These challenges motivate testing contrast adjustment, spatial smoothing, frequency filtering, gradient-based detection, thresholding and morphological refinement.

The primary segmentation metric is Intersection over Union:

`IoU = TP / (TP + FP + FN)`

Precision is `TP / (TP + FP)`, and recall is `TP / (TP + FN)`. IoU penalizes both false-positive and false-negative pixels. Precision and recall help explain which error type dominates. MSE and PSNR are used to compare restored images with their clean references in controlled degradation experiments; they are not substitutes for segmentation IoU.

The metric implementation treats two empty masks as a perfect match. This convention must remain consistent across all comparisons.

## 4. Baselines

Two development baselines were evaluated on the same 311-image development split.

| Baseline | Mean IoU | Std. IoU | Mean precision | Mean recall |
|---|---:|---:|---:|---:|
| Fixed global threshold, T=127 | 0.378255 | 0.171912 | 0.710584 | 0.517029 |
| Otsu threshold + 3×3 opening | 0.071449 | 0.138029 | 0.098287 | 0.831647 |

The fixed global threshold is the stronger of the two measured baselines. The later no-equalization ablation of Pipeline C records a higher development IoU. Otsu followed by opening has high recall but very low precision, consistent with excessive foreground detection. The global-threshold result is a meaningful reference point and must not be omitted simply because the later methods contain more processing stages.

## 5. Pipeline design

### 5.1 Pipeline A

Contrast stretching followed by Otsu thresholding.

### 5.2 Pipeline B

Contrast stretching, median filtering, adaptive Gaussian thresholding, and union with a Sobel-derived edge mask. The selected configuration uses a median kernel size of 7.

### 5.3 Pipeline C

Contrast stretching, optional histogram equalization, optional Gaussian smoothing, optional frequency-domain filtering, adaptive thresholding, and optional morphological opening/closing, hole filling and connected-component size filtering.

All methods use classical image-processing operations; no trained model is used.

**Figure 2 — Pipeline diagram.** The three pipelines with the data type and value range carried between consecutive stages. Optional Pipeline C stages are those disabled in the ablations of Section 6.

## 6. Development experiments and ablations

The initial end-to-end development comparison across 311 images is:

| Pipeline | Mean IoU | Std. IoU | Precision | Recall | Mean time (s/image) |
|---|---:|---:|---:|---:|---:|
| A | 0.069071 | 0.138494 | 0.093543 | 0.847516 | 0.002423 |
| B, median kernel 5 | 0.143058 | 0.069878 | 0.154210 | 0.741270 | 0.040346 |
| C, cutoff 35 | 0.084172 | 0.048272 | 0.089434 | 0.642584 | 0.295121 |

The recorded development summary includes one-factor-at-a-time sweeps for median kernel sizes 3, 5 and 7; frequency cutoffs 20, 35 and 50; global, Otsu and adaptive threshold methods; and morphology sizes 3, 5 and 7 with rectangular and elliptical structuring elements.

Four Pipeline C ablations remove one stage at a time:

| Ablation | Mean development IoU |
|---|---:|
| Without histogram equalization | 0.465223 |
| Without smoothing | 0.081230 |
| Without frequency filtering | 0.041093 |
| Without morphology | 0.081093 |

The no-equalization ablation indicates that equalization harms that particular Pipeline C configuration. It is not the selected final method. The original restricted candidate ranking selected Pipeline B with median kernel 7, but omitted the higher-scoring no-equalization configuration of C. This is a selection limitation; the recorded test evaluation is preserved unchanged.

**Important comparison:** Pipeline B's selected development IoU (0.212346) is still 0.1659 lower than the fixed-threshold baseline (0.378255), a relative reduction of 43.9%. The same gap appears on the held-out test set, where the baseline reaches 0.389072 against 0.194552 for Pipeline B, a reduction of approximately 50.0% relative to the baseline. The candidate-ranking code compares A/B/C candidates but does not include the fixed-threshold baseline in that ranking. Therefore B is the best candidate only in the original restricted ranking; C without equalization has the highest recorded development IoU.

**Figure 3 — Development comparison.** Bars are mean IoU over 311 images and whiskers one standard deviation; the two grey bars are the baselines and the three blue bars are the pipelines.

**Figure 4 — Parameter sweeps and ablations.** One-factor-at-a-time studies on the 311-image development split; bars are means and whiskers one standard deviation. (a) Pipeline B median kernel. (b) Pipeline C Gaussian cutoff. (c) Threshold method on a common contrast-stretched input. (d) Structuring-element size and shape in the Pipeline C morphology stage.

## 7. Final selection and held-out test result

The recorded selection was made from development experiments only: Pipeline B with median-filter kernel 7, development mean IoU 0.212346. The held-out test set contains 134 images. The recorded evaluation is:

| Metric | Result |
|---|---:|
| Mean IoU | 0.194552 |
| Sample standard deviation of IoU | 0.097079 |
| Best IoU | 0.505781 — 295.jpg |
| Worst IoU | 0.020183 — 032.jpg |
| Mean precision | 0.218888 |
| Mean recall | 0.707136 |
| Mean time per image | 0.065874 s |

The test result is lower than the development selection score. Precision is substantially lower than recall, indicating that many non-crack pixels are classified as foreground. Both baselines were evaluated once on the same held-out set in the same run, after the development selection was frozen:

| Method | Mean IoU | Std. IoU | Best IoU | Worst IoU | Mean precision | Mean recall |
|---|---:|---:|---:|---:|---:|---:|
| Fixed global threshold, T=127 | 0.389072 | 0.145499 | 0.724961 (218.jpg) | 0.026009 (125.jpg) | 0.757766 | 0.497414 |
| Otsu threshold + 3×3 opening | 0.051147 | 0.110800 | 0.747642 (491.JPG) | 0.010685 (032.jpg) | 0.060636 | 0.838828 |
| Pipeline B, median kernel 7 | 0.194552 | 0.097079 | 0.505781 (295.jpg) | 0.020183 (032.jpg) | 0.218888 | 0.707136 |

The fixed-threshold baseline is about twice the selected pipeline on the held-out set. The evidence therefore does not support the claim that the selected pipeline beats the baseline on test data.

## 8. Failure analysis

The saved Phase 3 notebook evaluates the selected pipeline per test image and ranks low-IoU cases. The five lowest-IoU cases in the recorded test output include 032.jpg (0.020183), 031.jpg (0.020848), 027.jpg (0.023054), 018.jpg (0.027354) and 025.jpg (0.030057). The full recorded top-20 table has been preserved in `experiments/worst_test_cases_top20.csv`; the evidence-backed aggregate interpretation is in `experiments/failure_analysis.md`.

The aggregate metrics establish one clear failure symptom: false-positive crack pixels are common, as indicated by low precision alongside higher recall. Pipeline B's adaptive threshold and Sobel-edge union are plausible sources of false detections on textured concrete. This is a hypothesis based on the method and aggregate metrics, not a verified visual category label.

A possible next experiment is to evaluate a stricter edge-union rule or require Sobel edges to be supported by the adaptive mask. Such a change must be recorded as a new development experiment. It must not be applied after using test results to choose parameters.

**Figure 5 — Failure examples (pending final asset insertion).** The repository contains the ranked filenames and per-stage diagnostic counts, but the rendered PNG panels are not checked in. Insert the panels generated by `experiments/render_failure_cases.py` after visually inspecting them; until then, do not treat this caption as evidence of a completed visual review.

## 9. NumPy verification and hand-worked examples

The original recorded Phase 3 checkpoint verified two NumPy implementations against OpenCV: a 3×3 mean filter and a global threshold. Both matched exactly, with maximum absolute difference 0. The worked calculations are in `experiments/hand_worked_examples_phase3.md`, and the original recorded comparison is in `experiments/numpy_verification_phase3.csv`.

To satisfy the individual-work requirement, ten additional shared NumPy reference operations are now organized in `src/numpy_ops.py`: global threshold, IoU, negative transform, contrast stretching, mean filter, median filter, Gaussian filter, Sobel magnitude, binary dilation and binary erosion. The proposed member-to-operation evidence mapping is in `experiments/numpy_assignment_matrix.md`. Automated tests are in `tests/test_numpy_ops.py`. These shared implementations are not by themselves proof of individual authorship; the evidence for each member's part is the two operations assigned in that mapping, each worked by hand and checked against the value the code prints.

The mean-filter center pixel is 50. With reflected border handling, the top-left neighbourhood has a mean of 210/9 = 23.33, rounded to 23. The threshold example uses T=5 and assigns 1 to pixels strictly below T and 0 otherwise. All ten operations are now worked by hand in `experiments/hand_worked_examples_phase3.md`, and every worked result agrees with the value `src/numpy_ops.py` prints for the same input.

## 10. Deployment and reproducibility

The modular implementation is in `src/`, with pinned dependencies in `requirements.txt`. The selected settings are in `configs/final_config.json`. Run one image with:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --output prediction.png
```

The CLI reports crack-pixel count, crack-area percentage, and per-stage processing times. Stage timing is implemented in `src/profiling.py`; tests confirm that profiled predictions match the standard pipeline.

Reproduce the saved split evaluation with:

```bash
python -m src.evaluate_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv test_set.csv --split-name test
```

Run unit tests with:

```bash
python -m unittest discover -s tests -v
```

The organized notebooks are in `notebooks/`. The dedicated `03_noise_robustness.ipynb` and CLI are provided to run the controlled-noise and restoration experiments on the 311-image development split only. The four generated result CSVs are not currently committed, so these experiments remain pending until run against the raw dataset. The corresponding CLI is `python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv development_set.csv`; use `--skip-restoration` or `--skip-noise` to run the two experiment families separately. The CLI writes the four result CSVs.

### Optional work beyond the requirements

The repository also carries two pieces of work that the specification treats as optional. The first is lossless compression of the final mask. Run-length encoding and Huffman coding of the same run lengths round-trip all 134 test masks exactly; measured against 1-bit packed masks, which is the fair baseline for a binary image, run-length coding is 4.45 times smaller and Huffman 6.04 times, or 35.6 and 48.3 times against `uint8` storage. The second is a speed optimization. The frozen pipeline builds five edge maps and uses only the Sobel one; a fast path that computes Sobel alone cuts the mean time per image from 64.63 ms to 34.55 ms, a factor of 1.87, and produces bit-identical predictions on all 134 test images, so no accuracy claim above changes. Both additions are covered by test modules that join the existing suite, which runs on every push.

## 11. Limitations, ethical considerations and future work

The method is sensitive to concrete texture, illumination and edge-like background structures. Its recorded test precision is low, and the test IoU is modest. The dataset may not represent every concrete type, camera, lighting condition, surface age or field environment. The pixel-area percentage is an image-space measurement, not a physical crack-width or structural-risk estimate.

A false negative could contribute to an overlooked defect if the output were treated as a safety decision. A false positive could create unnecessary inspection work. Therefore, predictions must be reviewed by qualified personnel and must never be used as the sole basis for declaring a structure safe or unsafe. The project does not infer a structural diagnosis.

Future work should focus on reducing false positives using development-only experiments, evaluating additional datasets and acquisition conditions, and documenting the limits of generalization. Any revised configuration must be selected on development data and evaluated once on the held-out test set.

## 12. Team contributions

The table below reflects the team's assigned work packages.

| Member | Assigned package | Expected code/evidence to verify |
|---|---|---|
| Nousiba Adel | Tech lead, data and baselines | `src/data.py`, split manifests, `baseline_results_dev.csv` |
| Nada Elshahat | Image enhancement | `src/enhancement.py` and enhancement experiments |
| Maryam Yasser | Restoration and frequency processing | `src/restoration.py`, `src/frequency.py` and restoration experiments |
| Mariam Emad | Segmentation and thresholding | `src/segmentation.py`, `src/pipeline.py` and threshold experiments |
| Yasmin Salah | Morphology and evaluation | `src/morphology.py`, `src/evaluate.py`, `src/metrics.py` and evaluation evidence |

## 13. Conclusion

The project implements three modular classical segmentation pipelines, two baselines, parameter sweeps, four ablations, NumPy/library verification and a held-out evaluation for the selected Pipeline B configuration. Pipeline B with median kernel 7 was selected in the original restricted candidate ranking, which excluded the higher-scoring no-equalization C ablation (0.465223). However, the fixed global-threshold baseline is substantially stronger on development data, and the selected pipeline has low precision on the held-out test set. The project should therefore be presented as an honest experimental study with clear limitations, not as a fully solved or safety-certified crack-detection system.

## References

1. Çağlar Fırat Özgenel, *Concrete Crack Segmentation Dataset*, Mendeley Data, https://doi.org/10.17632/jwsn7tfbrp.1.
2. Alamein International University, Faculty of Computer Science & Engineering, *CSE281 Digital Image Processing — Course Project Specification*.
3. OpenCV documentation, https://docs.opencv.org/.
4. NumPy documentation, https://numpy.org/doc/.
5. SciPy documentation, https://docs.scipy.org/doc/scipy/.


### Submission maintenance note

AI-assisted review helped identify and correct restoration-filter edge cases, align image loading, add regression tests and improve reproducibility documentation. The team must personally verify and defend these changes and confirm individual authorship. Historical experimental results were not recomputed by this maintenance pass. The PDF and slide deck need synchronization with this revised source before final submission.
