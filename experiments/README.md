# Reproducible experiment outputs

Run the following command from the repository root after downloading the dataset
and placing its `rgb/` and `BW/` folders under the same dataset root used by
`src.data.load_pair`:

```bash
# Segmentation robustness only
python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv development_set.csv --skip-restoration

# Restoration filter comparison only
python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset --split-csv development_set.csv --skip-noise
```

The runner deliberately accepts only `development_set.csv`. It evaluates the frozen
configuration in `configs/final_config.json` under Gaussian and salt-and-pepper noise
at three levels and three fixed seeds. It writes per-run and grouped summary CSVs.
It also compares mean, Gaussian and median restoration filters using MSE and PSNR.
Use `--skip-restoration` to run only final-pipeline segmentation robustness, or `--skip-noise` to run only the restoration-filter comparison. At least one experiment family must remain enabled.

Generated files:
- `final_pipeline_noise_robustness_per_run.csv`
- `final_pipeline_noise_robustness_summary.csv`
- `restoration_filter_comparison_per_run.csv`
- `restoration_filter_comparison_summary.csv`

Do not run this script on the held-out test split. The test set remains reserved for
the final, frozen evaluation. The script does not fabricate results: the CSV files
are created only after it has processed the actual local dataset.

## Original archived results

The repository's December 4 ZIP contains original per-image CSVs, a restoration comparison, candidate ranking and an experiment log. Extract them with `python experiments/restore_archived_results.py`. These are historical records, not newly run experiments. Preserve unknown authors and seeds as unknown until confirmed by the team.

## Failure panels

`experiments/failure_examples/` holds the 20 worst-case failure panels, one PNG
per image named after the image it shows, plus `stage_metrics.csv`. They are
committed to the repository. If only `experiments/Experiments.zip` is at hand,
restore them with:

```bash
python experiments/extract_failure_panels.py
```

This writes the panels into `experiments/failure_examples/`, leaves existing
files untouched and recomputes nothing. It does not touch `report/figures/`;
the report figures are committed separately.
