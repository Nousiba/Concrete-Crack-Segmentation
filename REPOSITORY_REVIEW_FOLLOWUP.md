# Repository review follow-up

This branch applies reproducibility and repository-layout fixes without changing
historical experiment metrics, the final PDF, or the presentation.

## Implemented on this branch

- Added `data/download_dataset.py` using the documented Mendeley public
  dataset endpoint. It downloads a uniquely identified archive and safely
  extracts it; ambiguous or unavailable API responses direct the user to the
  official dataset page.
- Updated `data/README.md` and the root `README.md` with the download command,
  expected folder layout, and split-preservation guidance.
- Added `app/streamlit_app.py` as a package entry point while retaining the
  root `streamlit_app.py` used by the existing Streamlit Cloud deployment.
- Updated `app/README.md` to document both entry points.
- Added `experiments/extract_report_figures.py` to extract archived images
  into `report/figures/`, and documented the helper in
  `experiments/README.md`.

## Evidence integrity and items requiring team confirmation

- The experiment log's author and random-seed fields remain blank where the
  original records do not identify them. Do not guess authorship or seeds.
- The 20-case failure analysis remains metric-based. Visual subcategories
  should be added only after a team member inspects the rendered panels.
- The figure extraction helper makes archived images accessible locally;
  it does not itself commit binary image files to this branch.
- The final PDF and PowerPoint are intentionally unchanged.

## Commands

```bash
python data/download_dataset.py
python experiments/extract_report_figures.py
streamlit run streamlit_app.py
```
