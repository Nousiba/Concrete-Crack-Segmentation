# Concrete Crack Segmentation Using Classical Digital Image Processing

**Course:** CSE281 — Digital Image Processing  
**Institution:** Alamein International University, Faculty of Computer Science & Engineering  
**Dataset:** Concrete Crack Segmentation (Çağlar Fırat Özgenel, Mendeley Data)  
**Dataset DOI:** [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1)

## Project overview

This project segments crack pixels in real concrete-surface photographs using classical image processing only. It produces a binary crack mask and estimates crack area in pixels and as a percentage of the image. No neural network or learned model is used.

The task is challenging because concrete texture, illumination changes, low contrast, noise, thin cracks and discontinuous crack structures can cause false detections or missed pixels.

## Submission artifacts

- [Technical report source (Markdown)](report/technical_report.md) — current editable report source.
- [Technical report (PDF)](report/technical_report.pdf) and [presentation (PowerPoint)](report/Presentation.pptx) — existing exports; **these binary files still need to be regenerated from the current report and slide content before final submission**.
- [Archived experiment evidence (ZIP)](experiments/Experiments.zip)
- [Source code](src/), [notebooks](notebooks/), and [dataset instructions](data/README.md)
- [Automated test results](https://github.com/Nousiba/Concrete-Crack-Segmentation/actions/runs/48628321956) — historical successful run on the code revision of 10 December 2026 (`f58ae2b`); rerun CI for this branch before merging.

The repository's `main` branch is the submission reference. The historical `v1.0` tag predates the final merge and should not be used to download the current submission.

## Live demo

A deployed public demo runs the frozen final pipeline on any uploaded concrete photograph: [concrete-crack-segmentation-cfonrfy9zvjmbnncc4aofq.streamlit.app](https://concrete-crack-segmentation-cfonrfy9zvjmbnncc4aofq.streamlit.app). The app entry point is `streamlit_app.py`; the deployment installs `requirements.txt` and the system packages in `packages.txt` (`libgl1`, `libglib2.0-0`, needed by OpenCV).

## Team and assigned work packages

| Member | Assigned work package |
|---|---|
| Nousiba Adel | Tech lead, repository integration, data and baseline work |
| Nada Elshahat | Image enhancement |
| Maryam Yasser | Restoration and frequency-domain processing |
| Mariam Emad | Segmentation and thresholding |
| Yasmin Salah | Morphological refinement and evaluation |
| Menna Ahmed | Work package and evidence to be confirmed by the team |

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

This table records only what the development run measured: mean IoU, sample standard deviation, mean precision and mean recall. Best and worst image and mean time per image were not recorded for the development baselines in this run, so those columns are absent rather than left blank.

The fixed global-threshold baseline is substantially stronger than the other baseline and all three initial pipelines on this development split.

### Initial end-to-end pipeline comparison (311 images)

| Pipeline | Mean IoU | Std. IoU | Mean precision | Mean recall | Mean time/image (s) |
|---|---:|---:|---:|---:|---:|
| A: contrast stretch + Otsu | 0.069071 | 0.138494 | 0.093543 | 0.847516 | 0.002423 |
| B: contrast stretch + median(5) + adaptive threshold + Sobel union | 0.143058 | 0.069878 | 0.154210 | 0.741270 | 0.040346 |
| C: contrast stretch + Gaussian smoothing + frequency filtering + adaptive threshold + morphology | 0.084172 | 0.048272 | 0.089434 | 0.642584 | 0.295121 |

A development median-kernel sweep selected Pipeline B with kernel size 7, with mean IoU **0.212346**. This is the best recorded candidate in the original restricted ranking, but not the best recorded development configuration: Pipeline C without equalization scored 0.465223 and the fixed-threshold baseline scored 0.378255. The historical selection is retained rather than changed after test evaluation. Pipeline B is 0.1659 lower in absolute mean IoU, a relative reduction of 43.9%. This comparison must remain explicit in the report and presentation.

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

### Held-out test results for the two baselines (134 images)

Both baselines were also evaluated once on the same held-out test set, in the same run, after the development selection was frozen:

| Method | Mean IoU | Std. IoU | Best IoU | Worst IoU | Mean precision | Mean recall |
|---|---:|---:|---:|---:|---:|---:|
| Fixed global threshold (T=127) | **0.389072** | 0.145499 | 0.724961 (218.jpg) | 0.026009 (125.jpg) | 0.757766 | 0.497414 |
| Otsu + 3×3 opening | 0.051147 | 0.110800 | 0.747642 (491.JPG) | 0.010685 (032.jpg) | 0.060636 | 0.838828 |
| Pipeline B, kernel 7 | 0.194552 | 0.097079 | 0.505781 (295.jpg) | 0.020183 (032.jpg) | 0.218888 | 0.707136 |

The fixed threshold is approximately twice the selected pipeline on the held-out test set (approximately 100% higher relative to B; B is approximately 50% lower relative to the baseline). The low precision of Pipeline B indicates many false-positive crack pixels; neither result may be described as production-ready crack detection.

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
├── configs/
│   ├── final_config.json
│   ├── pipeline_A.json
│   ├── pipeline_B.json
│   └── pipeline_C.json
├── data/README.md
├── notebooks/
│   ├── 01_image_analysis.ipynb
│   ├── 02_results.ipynb
│   └── 03_noise_robustness.ipynb
├── experiments/
│   ├── Experiments.zip
│   ├── failure_stage_counts.csv
│   ├── final_test_summary.csv
│   ├── experiment_log.csv
│   ├── pipeline_comparison_development.csv
│   ├── numpy_verification_phase3.csv
│   ├── numpy_assignment_matrix.md
│   ├── worst_test_cases_top20.csv
│   └── failure_analysis.md
├── app/
│   └── README.md
├── src/
│   ├── data.py
│   ├── enhancement.py
│   ├── evaluate.py
│   ├── evaluate_cli.py
│   ├── experiment_cli.py
│   ├── frequency.py
│   ├── metrics.py
│   ├── numpy_ops.py
│   ├── morphology.py
│   ├── pipeline.py
│   ├── profiling.py
│   ├── restoration.py
│   ├── run_pipeline.py
│   └── segmentation.py
├── tests/
│   ├── test_core.py
│   └── test_numpy_ops.py
├── streamlit_app.py
├── requirements.txt
├── packages.txt
└── report/
    ├── technical_report.pdf
    ├── Presentation.pptx
    ├── technical_report.md
    ├── submission_review.md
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
- Ten NumPy implementations, two per work package and one per member, live in `src/numpy_ops.py` and are checked against the OpenCV equivalents by `tests/test_numpy_ops.py`: seven are compared against OpenCV, six of them exactly and the Gaussian output to within one grey level, and the other three against hand-worked definitions in the same tests.

## Submission state

The code maintenance changes were merged into `main` on 10 December 2026. The historical `v1.0` tag remains older than `main`; use the default branch for the current code. The PDF and PowerPoint currently in `report/` are older exports and must be regenerated from the current Markdown report and reviewed slide content before they are treated as final. Team authorship confirmation and live-demo verification remain the responsibility of the team.

The noise-robustness and restoration results in the deck and report come from the corresponding cells of `notebooks/02_results.ipynb`, whose saved outputs are committed. `notebooks/03_noise_robustness.ipynb` regenerates the same runs as four per-run CSVs in `experiments/` for anyone who wants the raw numbers alongside the tables.

The test result in `experiments/final_test_summary.csv` is historical and must not be rerun for tuning.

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

## Submission review and archived evidence

Recover the original archived CSV and JSON results without running new experiments:

```bash
python experiments/restore_archived_results.py
```

With the original dataset available, generate visual panels for the previously ranked failures without choosing new parameters:

```bash
python -m experiments.render_failure_cases --dataset-root path/to/CrackDataset/CrackDataset
```

The review checklist in [report/submission_review.md](report/submission_review.md) records unresolved evidence and documentation tasks. AI-assisted maintenance changes must be reviewed and understood by the team, and must not be represented as independently authored student experiments.
