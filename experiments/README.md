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

## Noise and restoration results

`experiments/archived_results/restoration_noise_results.csv` and
`restoration_noise_summary.csv` are the archived filter-and-noise study,
extracted unchanged from `experiments/Experiments.zip`. The per-run file holds
16,794 rows over the 311 development images: two noise types (Gaussian and
salt and pepper), three levels (10, 20, 30), three seeds (11, 22, 33) and three
filters (mean, Gaussian, median), with MSE, PSNR and time for every run. The
summary file gives the mean per noise type, level and filter, and its means
recompute exactly from the per-run rows.

Those archived numbers are the source of the Gaussian-noise block of the
report's restoration table: 34.25, 33.84 and 33.14 dB at level 10 for the
Gaussian, mean and median filters, and the level 20 and level 30 values agree
to two decimals as well. They are not the source of the salt-and-pepper block.
At level 10 the report gives 23.51, 23.89 and 36.02 dB where the archive gives
23.73, 24.12 and 36.24, and the gap widens at level 30 (report 18.08, 18.43 and
24.11 against archive 18.87, 19.23 and 26.65). The report's table also carries
a standard deviation over seeds that the archive does not store, so the
salt-and-pepper column came from a different run that is not in the
repository.

`notebooks/03_noise_robustness.ipynb` carries saved outputs from a real run of
both studies on the 311-image development split (19 December 2026). The
displayed summary tables come from that run, and it reproduces the report's
Gaussian and salt-and-pepper restoration blocks, so the salt-and-pepper column
in the report is reproducible from the documented command even though the
archived pair does not match it.

The notebook also writes four files into `experiments/`:
`final_pipeline_noise_robustness_per_run.csv`,
`final_pipeline_noise_robustness_summary.csv`,
`restoration_filter_comparison_per_run.csv` and
`restoration_filter_comparison_summary.csv`. None of the four is committed;
re-running `python -m src.experiment_cli` with the dataset present regenerates
them. The archived pair above and the notebook's saved outputs are the noise
evidence the repository holds.

## Author and seed columns in experiment_log.csv

The `author` column names the member whose declared work package the row's
stage belongs to, following the role split in the repository README. The nine
end-to-end development evaluation rows are the evaluation package (Yasmin
Salah); the mean-filter verification row belongs with restoration (Maryam
Yasser) and the global-threshold verification row with data and baselines
(Nousiba Adel).

The `random_seed` column is empty in all eleven rows because none of these runs
draws a random sample: the pipeline evaluations and both filter verifications
are deterministic, so there is no seed to record rather than a missing one. The
runs that do draw samples are the noise studies, and they are not among these
eleven rows. Their seeds are fixed in code and recorded: `src/evaluate.py` and
`src/experiment_cli.py` use 11, 22 and 33, `src/data.py` defaults the noise
generators to 42, `notebooks/02_results.ipynb` and
`notebooks/03_noise_robustness.ipynb` call the studies with seeds 11, 22 and
33, and every row of
`experiments/archived_results/restoration_noise_results.csv` carries its own
seed value.
