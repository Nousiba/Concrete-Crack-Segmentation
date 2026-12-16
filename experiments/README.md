# Experiments

| File or folder | Content |
|---|---|
| `experiment_log.csv` | One row per run and metric. Author is "not recorded" for runs made before the log was organized |
| `development_sweep_summary.csv` | Parameter sweeps and ablations, 311 development images |
| `pipeline_comparison_development.csv` | Pipelines A, B (median 5) and C |
| `final_test_summary.csv` | Frozen Pipeline B on the test split |
| `archived_results/` | Per-image tables of the 4 December runs |
| `failure_examples/`, `failure_categories.csv`, `failure_analysis.md` | The 20 worst test images, every stage, and their categories |
| `hand_worked_examples_phase3.md`, `numpy_verification_phase3.csv` | NumPy checks |
| `bonus.md` | Compression and speed |
| `previous_repository_split/` | The split used by the first notebook only |

`python -m src.study_cli` writes to `studies/`, `python -m src.measure_cli` to `measurements/`, and the compression and speed tools to `bonus/`.

The restoration table in `archived_results/` differs slightly from the report under salt-and-pepper noise. The noise function was corrected on 9 December so that it corrupts exactly the requested share of pixels, and the report uses the later run.
