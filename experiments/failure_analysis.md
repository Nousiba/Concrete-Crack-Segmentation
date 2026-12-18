# Recorded test-set failure analysis

This file transcribes the 20 lowest-IoU rows already displayed by the executed
Phase 3 notebook. It does not rerun evaluation or change the frozen configuration.
The complete table is in `worst_test_cases_top20.csv`.

## Evidence-backed observation

The 20 lowest-IoU cases have precision between 0.0204 and 0.1004, while recall
ranges from 0.5342 to 0.8443. This is a consistent false-positive-dominated
failure pattern: many background pixels are labelled as crack. It is consistent
with the pipeline's union of adaptive-threshold and Sobel-edge masks, but the
specific causal stage remains a hypothesis until intermediate images are
visually reviewed.

## Proposed failure category

- **False-positive / texture-edge over-segmentation:** all 20 listed failures
  have low precision and substantially higher recall. The prediction labels
  too much of the image as crack.
- **Likely contributing stages (hypothesis):** adaptive thresholding and the
  unconditional Sobel union in Pipeline B.
- **Candidate fix for a new development-only experiment:** require Sobel edges
  to overlap or lie near adaptive-threshold foreground, or test a stricter edge
  threshold. Do not tune this using the held-out test set.

## Visual inspection status

The 20 panels are committed in `experiments/failure_examples/`, one PNG per case plus `stage_metrics.csv`, so the images this ranking refers to are in the repository and no longer only in a Drive folder.

`experiments/failure_categories.csv` records one visual category per case next to the per-case false-positive counts, IoU, precision and recall: `smooth, low-contrast surface` (2 cases), `stained or patchy surface` (5), `fine pore texture` (12) and `dark surface streaks` (1). The file does not record who assigned those categories, when, or from which view of the panels, and it should not be read as recording that.

The metric-based observation above is a statement about precision and recall, not a visual grouping, so it does not compete with the CSV. `experiments/failure_categories.csv` now uses the report's own category names, and its `note` column records the earlier label of every row so the fold stays visible: 027.jpg, 018.jpg and 025.jpg sit in the smooth low-contrast group where the report puts them, and the earlier `fine pore texture`, `stained or patchy surface` and `dark surface streaks` labels fold into the heavily textured group.

One thing the panels do not support: the report's third category, uneven illumination with bright patches where the adaptive threshold produces solid blobs, has no member among these 20 cases. Every panel shows fine texture speckle from the adaptive threshold rather than solid blobs in bright regions, so no row is assigned to it. If a later review finds such a case it belongs in that category, and the CSV should gain a row rather than stretch one of these.

## Reproducible visual review

Run `python -m experiments.render_failure_cases --dataset-root PATH` from the repository root. The script uses the historical ranking and frozen configuration, produces one panel per case with all returned stages, and does not recompute metrics or tune parameters. `experiments/failure_categories.csv` holds the categories recorded so far; anyone re-inspecting the panels should correct that file rather than start a second list.


## Reproduction audit (2026-12-10)
The original Drive split (311 development, 134 test, no overlap) differed from the repository manifests. Both earlier repository manifests are preserved in `previous_repository_split/`. The Drive manifests are restored to the root; all 20 archived worst cases were independently reproduced with the frozen B configuration, without tuning. Maximum absolute IoU discrepancy: 6.94e-17. Mean precision 0.067664; mean recall 0.712309. Adaptive threshold accounts for 1,397,075 false-positive pixels (73.2%); the Sobel union adds 512,520 (26.8%). Sobel contributes the majority in 3 of 20 cases; adaptive threshold dominates in the other 17. These are descriptive diagnostic results on previously evaluated cases, not a new test selection or evidence of improved performance. Figures were rendered locally; regenerate them with the documented renderer. Any future tuning must use development data only.
