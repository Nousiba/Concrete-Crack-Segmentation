# Dataset information and reproducible download

- **Dataset:** Concrete Crack Segmentation Dataset
- **Author:** Çağlar Fırat Özgenel
- **Source:** Mendeley Data
- **DOI:** [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1)
- **Licence:** CC BY 4.0 (see the dataset record for attribution terms)

The raw dataset is intentionally not committed to GitHub. Download it from the
published Mendeley record with:

```bash
python data/download_dataset.py
```

By default the archive is extracted under `data/raw/`. If the public API does
not expose one unambiguous downloadable archive, the script prints the official
dataset page for manual download. In that case, extract the archive so the
dataset root contains `rgb/` and `BW/`.

## Dataset structure

```text
CrackDataset/
├── rgb/   # concrete surface images
└── BW/    # corresponding binary ground-truth masks
```

The repository's fixed manifests describe 311 development pairs and 134
held-out test pairs (445 matched pairs total). Match files by the image and
mask columns in `development_set.csv` and `test_set.csv`; do not assume
extensions are identical. Keep these manifests unchanged when reproducing
reported results. The test set must remain held out until development
selection is frozen.

The Phase 3 Colab notebook's historical default location is
`/content/drive/MyDrive/CrackDataset/CrackDataset`. For local runs, provide
the actual extracted dataset root using the relevant `--dataset-root`
argument. Large raw image files are not stored in this repository.
