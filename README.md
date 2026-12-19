# Concrete Crack Segmentation Using Classical Digital Image Processing

**Course:** CSE281 — Digital Image Processing  
**Institution:** Alamein International University, Faculty of Computer Science & Engineering  
**Dataset:** Concrete Crack Segmentation (Çağlar Fırat Özgenel, Mendeley Data)  
**Dataset DOI:** [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1)

## Project overview

This project segments crack pixels in real concrete-surface photographs using classical image processing only. It produces a binary crack mask and estimates crack area in pixels and as a percentage of the image. No neural network or learned model is used.

The task is challenging because concrete texture, illumination changes, low contrast, noise, thin cracks and discontinuous crack structures can cause false detections or missed pixels.

## Final submission files

- [Technical report (PDF)](report/technical_report.pdf) — nine body pages plus appendices: the AI-assistance statement, the contribution table, and the frequency-domain filter comparison (pages 12-14).
- [Presentation (PowerPoint)](report/Presentation.pptx)
- [Archived experiment evidence (ZIP)](experiments/Experiments.zip)
- [Source code](src/), [notebooks](notebooks/), and [dataset instructions](data/README.md)
- [Automated test results](https://github.com/Nousiba/Concrete-Crack-Segmentation/actions/workflows/tests.yml) — the Python test workflow, run on every push to `main`.

The repository's `main` branch is the submission reference. The `v1.0` tag marks the release that was submitted; `main` has moved on since with the notebook output fixes, so the tag and `main` are no longer the same commit.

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

The report contribution table records the assigned packages and expected evidence paths.

## Dataset and split

- Matched image/mask pairs: **445**
- Development split: **311 images**
- Held-out test split: **134 images**
- Split manifests: `development_set.csv` and `test_set.csv`
- Dataset folders: `rgb/` and `BW/`
- Images are resized consistently when the longest side exceeds 1024 pixels; masks use nearest-neighbour interpolation.
- The test set is reserved for final evaluation and must not be used to select parameters.

The raw dataset is not duplicated in this repository. See [data/README.md](data/README.md) for the source, the expected folder layout and the download steps. Mendeley does not serve this record to anonymous scripted clients, so `python data/download_dataset.py --archive path/to/downloaded.zip` unpacks a manually downloaded ZIP and `python data/download_dataset.py --check` lists the missing rgb/BW pairs.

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
├── experiments-20261204T164921Z-1-001.zip
├── requirements.txt
├── packages.txt
├── streamlit_app.py
├── .github/
│   └── workflows/tests.yml
├── configs/
│   ├── final_config.json
│   ├── pipeline_A.json
│   ├── pipeline_B.json
│   └── pipeline_C.json
├── data/
│   ├── README.md
│   └── download_dataset.py
├── docs/
│   └── submission_review.md
├── notebooks/
│   ├── 01_image_analysis.ipynb
│   ├── 02_results.ipynb
│   └── 03_noise_robustness.ipynb
├── app/
│   ├── README.md
│   └── streamlit_app.py
├── src/
│   ├── compression.py
│   ├── compression_cli.py
│   ├── data.py
│   ├── enhancement.py
│   ├── evaluate.py
│   ├── evaluate_cli.py
│   ├── experiment_cli.py
│   ├── frequency.py
│   ├── metrics.py
│   ├── morphology.py
│   ├── numpy_ops.py
│   ├── pipeline.py
│   ├── pipeline_fast.py
│   ├── profiling.py
│   ├── restoration.py
│   ├── run_pipeline.py
│   ├── segmentation.py
│   └── speed_cli.py
├── tests/
│   ├── test_compression.py
│   ├── test_core.py
│   ├── test_notebook_syntax.py
│   ├── test_numpy_ops.py
│   ├── test_pipeline_fast.py
│   └── test_profiling.py
├── experiments/
│   ├── README.md
│   ├── Experiments.zip
│   ├── archived_results/
│   │   ├── restoration_noise_results.csv
│   │   └── restoration_noise_summary.csv
│   ├── failure_examples/ (20 panels and stage_metrics.csv)
│   ├── previous_repository_split/
│   │   ├── development_set.csv
│   │   └── test_set.csv
│   ├── bonus.md
│   ├── development_sweep_summary.csv
│   ├── experiment_log.csv
│   ├── experiment_run_checklist.md
│   ├── extract_failure_panels.py
│   ├── failure_analysis.md
│   ├── failure_categories.csv
│   ├── failure_stage_counts.csv
│   ├── final_test_summary.csv
│   ├── frequency_comparison/
│   │   ├── README.md
│   │   ├── cse281_frequency_repro.py
│   │   ├── cse281_matched_gaussian_check.py
│   │   ├── cse281_frequency_comparison_summary.csv
│   │   ├── cse281_frequency_comparison_per_image.csv
│   │   ├── matched_gaussian_summary.csv
│   │   ├── matched_gaussian_per_image.csv
│   │   └── figures/ (4 derived plots)
│   ├── hand_worked_examples_phase3.md
│   ├── numpy_assignment_matrix.md
│   ├── numpy_verification_phase3.csv
│   ├── pipeline_comparison_development.csv
│   ├── render_failure_cases.py
│   ├── restore_archived_results.py
│   ├── verify_numpy_ops.py
│   └── worst_test_cases_top20.csv
└── report/
    ├── technical_report.pdf
    ├── Presentation.pptx
    ├── technical_report.md
    ├── slides_outline.md
    ├── defense_questions.md
    ├── presentation_speaker_notes.md
    └── figures/ (10 figure PNGs)
```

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
- Use `notebooks/02_results.ipynb` for development sweeps, ablations and failure-case inspection, and `notebooks/03_noise_robustness.ipynb` for the controlled-noise experiments.
- Ten NumPy implementations, two per work package and one per member, live in `src/numpy_ops.py` and are checked against the OpenCV equivalents by `tests/test_numpy_ops.py`: seven are compared against OpenCV, six of them exactly and the Gaussian output to within one grey level, and the other three against hand-worked definitions in the same tests.

## Submission state

The final submission fixes and revised deliverables were merged into `main` on 18 December 2026 through pull requests #6 to #14, and the Python test workflow has passed on every revision merged since. The final PDF and PowerPoint are linked above. The `v1.0` tag points at the commit that was submitted; `main` has moved on since with the notebook output fixes committed on 19 December 2026.

The noise-robustness and restoration results in the deck and report come from the corresponding cells of `notebooks/02_results.ipynb`, whose saved outputs are committed. `notebooks/03_noise_robustness.ipynb` runs the same studies independently and writes four files into `experiments/` when it runs: `final_pipeline_noise_robustness_per_run.csv`, `final_pipeline_noise_robustness_summary.csv`, `restoration_filter_comparison_per_run.csv` and `restoration_filter_comparison_summary.csv`. None of the four is committed.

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

## Frequency-domain comparison appendix

The report's three appendix pages (12-14) record a low-pass frequency-versus-spatial comparison on the 311 development images: ideal, Butterworth (order 2) and Gaussian filters at D0 = 15, 35 and 60, the three spatial benchmarks, one response-matched Gaussian pair, and a spectrum and ringing example. The scripts, the result tables and the derived figures are in [experiments/frequency_comparison/](experiments/frequency_comparison/README.md), with the rerun commands and the run environment.

The appendix is a partial answer to Section 3.4 of the specification and says so: only the Gaussian at D0 = 35 has a matched spatial counterpart, the 3x3 spatial kernels are not blur-matched to the cutoffs, the inputs are clean, and no noise-injected comparison was run. The Section VI D0/IoU sweep and the Section VII.E controlled-noise study in the report remain separate results.

## Submission review and archived evidence

Recover the original archived CSV and JSON results without running new experiments:

```bash
python experiments/restore_archived_results.py
```

With the original dataset available, generate visual panels for the previously ranked failures without choosing new parameters:

```bash
python -m experiments.render_failure_cases --dataset-root path/to/CrackDataset/CrackDataset
```

The review checklist in [docs/submission_review.md](docs/submission_review.md) records unresolved evidence and documentation tasks.
