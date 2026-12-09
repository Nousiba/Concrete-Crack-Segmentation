# Concrete Crack Segmentation Using Classical Digital Image Processing

**Course:** CSE281 — Digital Image Processing  
**Institution:** Alamein International University, Faculty of Computer Science & Engineering  
**Dataset:** Concrete Crack Segmentation (Çağlar Fırat Özgenel, Mendeley Data)  
**Dataset DOI:** [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1)

## Project overview

This project detects and segments crack pixels in real concrete-surface photographs using **classical image processing only**. It produces a binary crack mask and estimates crack area in pixels and as a percentage of the image. No neural network or learned model is used.

The task is challenging because concrete texture, illumination changes, low contrast, noise, thin cracks and discontinuous crack structures can cause false detections or missed pixels. A single threshold is therefore treated as a baseline, not as a complete solution.

## Team and work packages

| Member | Work package |
|---|---|
| Nousiba Adel | Tech lead, repository integration, data and baseline work |
| Nada Elshahat | Image enhancement |
| Maryam Yasser | Restoration and frequency-domain processing |
| Mariam Emad | Segmentation and thresholding |
| Yasmin Salah | Morphological refinement and evaluation |

Each member should be able to explain the complete pipeline and their own implementation/experiments during the individual defense. The contribution table in the final report should be updated with the exact files and experiments committed by each member.

## Dataset and split

The project uses the public Concrete Crack Segmentation dataset by Çağlar Fırat Özgenel, containing concrete images with corresponding binary ground-truth masks.

- Matched image/mask pairs used: **445**
- Development split: **311 images**
- Held-out test split: **134 images**
- Split manifests: `development_set.csv` and `test_set.csv`
- Images and masks are resized consistently when the longest side exceeds 1024 pixels; masks use nearest-neighbour interpolation.
- The test set is reserved for final evaluation and must not be used to select parameters.

The dataset itself is not duplicated in this repository. See [data/README.md](data/README.md) for the expected local folder layout and source.

## Evaluation

**Primary metric — Intersection over Union (IoU):**

`IoU = TP / (TP + FP + FN)`

IoU directly measures overlap between the predicted crack pixels and the ground-truth crack pixels. Precision and recall are reported as supporting metrics. MSE and PSNR are used for restoration/noise experiments, not as substitutes for segmentation IoU.

## Project phases

### Phase 1 — Problem, data and image analysis

- Define crack-pixel segmentation and crack-area measurement.
- Verify image/mask pairs and create fixed development/test manifests.
- Analyse the real dataset and motivate the processing stages from its visual difficulties.
- Define IoU as the primary segmentation metric and implement supporting metrics.

### Phase 2 — Baselines and processing foundations

Two development baselines are recorded in `baseline_results_dev.csv`:

| Baseline | Mean IoU | Std. IoU | Mean precision | Mean recall |
|---|---:|---:|---:|---:|
| Fixed global threshold (T=127) | 0.4472 | 0.1820 | 0.7271 | 0.6021 |
| Otsu + 3×3 opening | 0.0628 | 0.1350 | 0.0825 | 0.8728 |

The fixed threshold is a surprisingly strong baseline on this split. Otsu + opening has high recall but very low precision, indicating substantial over-segmentation. These results are retained as measured; they are not presented as evidence that the final system is already accurate.

### Phase 3 — Pipelines, experiments and final evaluation

Three end-to-end classical pipelines are implemented in `src/pipeline.py`:

- **Pipeline A:** contrast stretching + Otsu threshold.
- **Pipeline B:** contrast stretching + median filtering + adaptive threshold + Sobel edge union.
- **Pipeline C:** contrast stretching, optional histogram equalization, Gaussian smoothing, optional frequency filtering, adaptive threshold and optional morphology.

Development comparison (311 images):

| Pipeline | Mean IoU | Std. IoU | Mean precision | Mean recall | Mean time/image (s) |
|---|---:|---:|---:|---:|---:|
| A | 0.0691 | 0.1385 | 0.0935 | 0.8475 | 0.0024 |
| B (kernel 5) | 0.1431 | 0.0699 | 0.1542 | 0.7413 | 0.0403 |
| C (cutoff 35) | 0.0842 | 0.0483 | 0.0894 | 0.6426 | 0.2951 |

One-factor-at-a-time sweeps and four Pipeline C ablations are recorded in `experiments/experiment_log.csv`. The highest measured development IoU among the recorded candidates is **Pipeline B with median kernel 7**, mean IoU **0.212346** on 311 development images. This is the frozen development selection; the separate experimental Pipeline C ablation score is not substituted for the selected configuration.

Held-out test result for the selected Pipeline B (134 images):

| Metric | Result |
|---|---:|
| Mean IoU | 0.194552 |
| Std. IoU (sample) | 0.097079 |
| Best IoU | 0.505781 (295.jpg) |
| Worst IoU | 0.020183 (032.jpg) |
| Mean precision | 0.218888 |
| Mean recall | 0.707136 |
| Mean processing time/image | 0.065874 s |

The result shows a recall-heavy model with many false-positive crack pixels. This limitation is reported honestly rather than hidden.

## Repository structure

```text
.
├── README.md
├── Concrete_Crack_Phase1_2_v5_Copy.ipynb
├── CSE281_Phase3_Concrete_Crack_FIXED.ipynb
├── development_set.csv
├── test_set.csv
├── baseline_results_dev.csv
├── dev_per_image_trivial.csv
├── configs/
│   └── final_config.json
├── data/
│   └── README.md
├── experiments/
│   ├── experiment_log.csv
│   ├── pipeline_comparison_development.csv
│   ├── numpy_verification_phase3.csv
│   └── hand_worked_examples_phase3.md
├── src/
│   ├── data.py
│   ├── enhancement.py
│   ├── evaluate.py
│   ├── frequency.py
│   ├── metrics.py
│   ├── morphology.py
│   ├── pipeline.py
│   ├── restoration.py
│   ├── run_pipeline.py
│   └── segmentation.py
└── report/
    ├── technical_report.md
    └── slides_outline.md
```

## Setup and run

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Run the selected configuration on a local grayscale or RGB image:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --output prediction.png
```

Choose a different pipeline explicitly when needed:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline A --output prediction_A.png
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline C --output prediction_C.png
```

The command writes a binary mask (white crack pixels on black background) and prints the crack-pixel count and crack-area percentage.

## Reproducibility and evidence

- Install dependencies from `requirements.txt`.
- Keep the split CSV files unchanged when reproducing the reported experiments.
- Run the Phase 3 notebook from top to bottom in Google Colab after setting the dataset folder as described in `data/README.md`.
- The notebook selects parameters using development data before evaluating the held-out test set.
- The hand-worked examples and NumPy/OpenCV checks are in `experiments/`.
- Do not compare results from different image resizing, split, or mask conventions as if they were the same experiment.

## Known limitations and final-submission checklist

The current measured test result has low precision and a substantial gap between development and test performance. The report must discuss this limitation and the failure cases, not claim production-level crack detection.

Before the final course submission, verify that the final report PDF and presentation slides are exported into `report/`, that the held-out per-image test CSV and visual failure examples are included, that all stage timing and noise-level/seed results are exported from the notebook, and that the final Git commit is tagged `v1.0`. The repository currently contains editable report and slide-source documents; these are not substitutes for the required PDF and presentation exports.
