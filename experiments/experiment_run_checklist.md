# Final experiment run checklist

## Before running

- Confirm the dataset root contains `rgb/` and `BW/`.
- Confirm `development_set.csv` has 311 rows and `test_set.csv` has 134 rows.
- Keep the split manifests unchanged.
- Keep `configs/final_config.json` frozen as Pipeline B with median kernel 7.
- Do not use the held-out test set for tuning.

## Required development-only experiments

From the repository root:

```bash
python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv development_set.csv --skip-restoration
python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv development_set.csv --skip-noise
```

The first command creates:
- `final_pipeline_noise_robustness_per_run.csv`
- `final_pipeline_noise_robustness_summary.csv`

The second creates:
- `restoration_filter_comparison_per_run.csv`
- `restoration_filter_comparison_summary.csv`

Do not claim these experiments are complete until the four files exist and contain rows for all expected noise types, levels, seeds and filters.

## Verification

```bash
python -m unittest discover -s tests -v
```

The new NumPy operations are checked by `tests/test_numpy_ops.py`. Every member must personally review their assigned two functions and record one experiment they actually ran.

## Final evidence to add

- Four controlled-noise/restoration CSVs.
- Visual-only failure panels for the saved 20 worst test filenames under `experiments/failure_examples/`.
- Final report PDF (8–10 pages, excluding references/appendix).
- Final slide deck (10-minute pitch, every member speaks).
- Updated contribution table verified against Git history.
- A clean-machine demo run.

Do not create or move the `v1.0` tag until the required evidence and binary deliverables have been reviewed.
