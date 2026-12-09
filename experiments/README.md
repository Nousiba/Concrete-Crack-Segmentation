# Reproducible experiment outputs

Run the following command from the repository root after downloading the dataset
and placing its `rgb/` and `BW/` folders under the same dataset root used by
`src.data.load_pair`:

```bash
python -m src.experiment_cli --dataset-root path/to/CrackDataset/CrackDataset
```

The runner deliberately accepts only `development_set.csv`. It evaluates the frozen
configuration in `configs/final_config.json` under Gaussian and salt-and-pepper noise
at three levels and three fixed seeds. It writes per-run and grouped summary CSVs.
It also compares mean, Gaussian and median restoration filters using MSE and PSNR.
Use `--skip-restoration` to run only the final-pipeline robustness experiment.

Generated files:
- `final_pipeline_noise_robustness_per_run.csv`
- `final_pipeline_noise_robustness_summary.csv`
- `restoration_filter_comparison_per_run.csv`
- `restoration_filter_comparison_summary.csv`

Do not run this script on the held-out test split. The test set remains reserved for
the final, frozen evaluation. The script does not fabricate results: the CSV files
are created only after it has processed the actual local dataset.
