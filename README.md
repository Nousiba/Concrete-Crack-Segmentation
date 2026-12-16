# Concrete Crack Segmentation Using Classical Image Processing

CSE281 Digital Image Processing, Alamein International University.

The program takes a photograph of a concrete surface and returns a binary crack mask, the crack area, the longest crack candidate with its bounding box, and a decision: *inspect* or *no long crack found*. It is meant as a screening aid for a building-inspection engineer. A missed crack hides a defect; a false alarm wastes an inspection. No learned model is used, and the output is not a structural-safety assessment.

- Report: [report/technical_report.pdf](report/technical_report.pdf)
- Slides: [report/Presentation.pptx](report/Presentation.pptx)
- Demo: [Streamlit app](https://concrete-crack-segmentation-cfonrfy9zvjmbnncc4aofq.streamlit.app)
- Dataset: [Concrete Crack Segmentation, Ç. F. Özgenel, Mendeley Data](https://data.mendeley.com/datasets/jwsn7tfbrp/1), DOI 10.17632/jwsn7tfbrp.1, CC BY 4.0

## Results

Mean IoU; the standard deviation is over images.

| Method | Development (311) | Test (134) | Test precision | Test recall |
|---|---:|---:|---:|---:|
| Fixed threshold, T = 127 | 0.3783 ± 0.1719 | **0.3891 ± 0.1455** | 0.7578 | 0.4974 |
| Otsu + 3×3 opening | 0.0714 ± 0.1380 | 0.0511 ± 0.1108 | 0.0606 | 0.8388 |
| Pipeline A | 0.0691 ± 0.1385 | not tested | | |
| **Pipeline B, median 7 (frozen)** | 0.2123 ± 0.1017 | 0.1946 ± 0.0971 | 0.2189 | 0.7071 |
| Pipeline C | 0.0842 ± 0.0483 | not tested | | |
| Pipeline C without equalization | **0.4652 ± 0.1176** | not tested | | |

The frozen pipeline does not beat the fixed threshold. Pipeline C without equalization scored highest on development data, but the original candidate ranking left it out, so it was never selected. The report explains both points and the failure categories behind them.

## Pipelines

- **A:** contrast stretch, Otsu threshold.
- **B:** contrast stretch, median filter, adaptive threshold, union with a Sobel edge mask. Optional: a gated edge union and removal of small components.
- **C:** contrast stretch, histogram equalization, Gaussian smoothing, Gaussian low-pass in the frequency domain, adaptive threshold, morphological refinement. Every middle stage can be switched off.

Settings are in `configs/`. The final one is `configs/final_config.json`.

## Setup

Python 3.11.

```bash
git clone https://github.com/Nousiba/Concrete-Crack-Segmentation.git
cd Concrete-Crack-Segmentation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/download_dataset.py  # or add --archive FILE.zip, see data/README.md
```

## Run

```bash
# One photograph: mask, measurement, decision and time per stage
python -m src.run_pipeline photo.jpg --output prediction.png

# Reproduce the test metrics of the final pipeline
python -m src.evaluate_cli --dataset-root data/CrackDataset

# Measurement table and decision for every test image
python -m src.measure_cli --dataset-root data/CrackDataset

# Development experiments (method comparisons, ranking, noise)
python -m src.study_cli --dataset-root data/CrackDataset --author "Your Name"

# Demo and tests
streamlit run streamlit_app.py
python -m unittest discover -s tests -v
```

`study_cli` accepts `development_set.csv` only. Use `--studies` to run some of: enhancement, restoration, frequency, detectors, morphology, resolution, ranking, noise.

## Repository

| Path | Content |
|---|---|
| `src/` | Loading, metrics, filters, segmentation, morphology, pipelines, evaluation and command-line tools |
| `src/numpy_ops.py` | Ten operations written in NumPy and checked against OpenCV in `tests/` |
| `configs/` | One file per pipeline and the final configuration |
| `development_set.csv`, `test_set.csv` | The fixed 311/134 split |
| `notebooks/` | 01 image analysis, 02 results, 03 additional experiments; `archive/` has the first notebooks |
| `experiments/` | Experiment log, saved results, failure figures, hand-worked examples, bonus results |
| `streamlit_app.py` | Demo; it stays at the root because the hosted app starts from there |
| `report/` | Report (PDF and LaTeX source) and slides |

## Team

| Member | Work package |
|---|---|
| Nousiba Adel | Tech lead, data and baselines |
| Nada Elshahat | Enhancement |
| Maryam Yasser | Restoration and frequency domain |
| Mariam Emad | Segmentation |
| Yasmin Salah | Morphology and evaluation |

An AI coding assistant was used for code review, parts of the test and experiment code, and editing. The report states where.
