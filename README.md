# Concrete Crack Segmentation Using Classical Digital Image Processing

**Course:** CSE281 — Digital Image Processing  
**Institution:** Alamein International University, Faculty of Computer Science & Engineering  
**Dataset:** Concrete Crack Segmentation (Çağlar Fırat Özgenel, Mendeley Data)  
**Dataset DOI:** [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1)

## Project overview

This project segments crack pixels in real concrete-surface photographs using classical image processing only. It produces a binary crack mask and estimates crack area in pixels and as a percentage of the image. No neural network or learned model is used.

The task is challenging because concrete texture, illumination changes, low contrast, noise, thin cracks and discontinuous crack structures can cause false detections or missed pixels.

## Team and assigned work packages

| Member | Assigned work package |
|---|---|
| Nousiba Adel | Tech lead, repository integration, data and baseline work |
| Nada Elshahat | Image enhancement |
| Maryam Yasser | Restoration and frequency-domain processing |
| Mariam Emad | Segmentation and thresholding |
| Yasmin Salah | Morphological refinement and evaluation |

The report contribution table records the assigned packages and expected evidence paths. The team must confirm exact authorship against the Git commit history before final submission.

## Dataset and split

- Matched image/mask pairs: **445**
- Development split: **311 images**
- Held-out test split: **134 images**
- Split manifests: `development_set.csv` and `test_set.csv`
- Dataset folders: `rgb/` and `BW/`
- Images are resized consistently when the longest side exceeds 1024 pixels; masks use nearest-neighbour interpolation.
- The test set is reserved for final evaluation and must not be used to select parameters.

The raw dataset is not duplicated in this repository. See [data/README.md](data/README.md) for the source and expected folder layout.

## Metrics

**Primary segmentation metric — Intersection over Union (IoU):**

`IoU = TP / (TP + FP + FN)`

Precision and recall are reported as supporting metrics. MSE and PSNR are used for restoration/noise experiments, not as substitutes for segmentation IoU.

## Baselines and pipeline results

### Development baselines (311 images)

| Baseline | Mean IoU | Std. IoU | Mean precision | Mean recall |
|---|---:|---:|---:|---:|
| Fixed global threshold (T=127) | **0.378255** | 0.171912 | 0.710584 | 0.517029 |
| Otsu + 3×3 opening | 0.071449 | 0.138029 | 0.098287 | 0.831647 |

The fixed global-threshold baseline is substantially stronger than the other baseline and all three initial pipelines on this development split.

### Initial end-to-end pipeline comparison (311 images)

| Pipeline | Mean IoU | Std. IoU | Mean precision | Mean recall | Mean time/image (s) |
|---|---:|---:|---:|---:|---:|
| A: contrast stretch + Otsu | 0.069071 | 0.138494 | 0.093543 | 0.847516 | 0.002423 |
| B: contrast stretch + median(7) + adaptive threshold + Sobel union | 0.212346 | 0.101684 | 0.241186 | 0.704336 | Not recorded in this comparison |
| C: contrast stretch + Gaussian smoothing + frequency filtering + adaptive threshold + morphology | 0.084172 | 0.048272 | 0.089434 | 0.642584 | Not recorded in this comparison |

A development median-kernel sweep gave Pipeline B (kernel 7) a mean IoU of **0.212346**, the highest among the three unmodified pipelines. However, the fixed-threshold baseline scored **0.378255**, and the Pipeline C ablation without histogram equalization scored **0.465223** on development data. Thus B is the recorded test-evaluated candidate, not the best overall development configuration. The no-equalization C ablation has no test result and must not be evaluated on the test split now.

### Recorded held-out test result for Pipeline B, kernel 7 (134 images)

| Metric | Result |
|---|---:|
| Mean IoU | 0.194552 |
| Sample standard deviation of IoU | 0.097079 |
| Best IoU | 0.505781 (295.jpg) |
| Worst IoU | 0.020183 (032.jpg) |
| Mean precision | 0.218888 |
| Mean recall | 0.707136 |
| Mean processing time/image | 0.065874 s |

The saved final test-evaluation pass reported Fixed threshold 127 (mean IoU 0.389072), Otsu + opening (0.051147), and Pipeline B (kernel 7; 0.194552). These are descriptive test results only and were not used to tune parameters. The test cells must not be rerun. The low precision of Pipeline B indicates many false-positive crack pixels; the result must not be described as production-ready crack detection.

## Pipeline definitions

- **Pipeline A:** contrast stretching followed by Otsu thresholding.
- **Pipeline B:** contrast stretching, median filtering, adaptive thresholding and union with a Sobel-derived edge mask.
- **Pipeline C:** contrast stretching, optional histogram equalization, Gaussian smoothing, optional frequency-domain filtering, adaptive thresholding and optional morphological refinement.

All three pipelines are implemented in `src/pipeline.py`. The selected configuration is stored in `configs/final_config.json`.

## Repository structure

```text
.
├── README.md
├── development_set.csv
├── test_set.csv
├── baseline_results_dev.csv
├── dev_per_image_trivial.csv
├── configs/final_config.json
├── data/README.md
├── experiments/
│   ├── experiment_log.csv
│   ├── pipeline_comparison_development.csv
│   ├── numpy_verification_phase3.csv
│   └── hand_worked_examples_phase3.md
├── src/
│   ├── data.py
│   ├── enhancement.py
│   ├── evaluate.py
│   ├── evaluate_cli.py
│   ├── frequency.py
│   ├── metrics.py
│   ├── morphology.py
│   ├── pipeline.py
│   ├── restoration.py
│   └── segmentation.py
├── tests/test_core.py
└── report/
    ├── technical_report.md
    └── slides_outline.md
```

The Phase 1/2 and Phase 3 notebooks are also stored at the repository root.

## Setup

Python 3.11 is the recommended environment.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run and verify

Run the core unit tests:

```bash
python -m unittest discover -s tests -v
```

Run a selected pipeline on one image:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --output prediction.png
```

The default configuration is Pipeline B with median kernel 7. Override the pipeline when comparing methods:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline A --output prediction_A.png
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline C --output prediction_C.png
```

Reproduce the saved final evaluation from the fixed test manifest (run from the repository root):

```bash
python -m src.evaluate_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv test_set.csv --split-name test
```

The dataset root must contain `rgb/` and `BW/`. The evaluation command writes per-image and summary CSV files under `experiments/`. Do not use test results to tune or change parameters.

## Reproducibility and experiment evidence

- Keep the split CSV files unchanged.
- Use the pinned package versions in `requirements.txt`.
- Use the Phase 3 notebook for development sweeps, ablations, failure-case inspection and controlled-noise experiments.
- The two NumPy implementations are checked against OpenCV and have hand-worked examples in `experiments/`.
- The notebook's final-pipeline noise-robustness cell must be run in Colab to generate its per-run and summary CSV files. Those measurements are not claimed until the generated files are saved.
- Save the per-image test CSV and actual failure-case figures generated by the notebook before exporting the report.

## Current submission gaps

The repository contains editable report and slide-source Markdown, but the required report PDF and final slide deck are not yet present in `report/`. The current checked-in experiment evidence also does not include the complete parameter-sweep/ablation exports, final test per-image CSV, failure-case images, or completed final-pipeline noise-robustness CSVs. These must be generated from the notebook with the dataset available and added before tagging the submission.

The final course submission requires the repository, an 8–10 page technical report PDF, final presentation slides and a live demo. Tag the final reviewed commit as `v1.0` only after all deliverables are present and checked.


## Controlled-noise and restoration experiments

Run the reproducible development-only experiments after downloading the dataset:

```bash
python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset
```

This produces per-run and summary CSV files for the frozen final pipeline under
Gaussian and salt-and-pepper noise at three levels and three fixed seeds. It also
compares mean, Gaussian and median restoration filters using MSE and PSNR.
See [experiments/README.md](experiments/README.md) for details. The runner rejects
the held-out test manifest; do not use test data for tuning.
