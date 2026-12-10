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

The executed Phase 3 notebook displayed input, ground-truth and prediction panels for the worst cases and saved them to the team's Colab Drive folder; those PNG files are not checked into this repository. The categories above are therefore drawn from the recorded per-image metrics rather than from the images themselves, and no visual subcategory such as uneven lighting or touching cracks is claimed. Regenerating the panels for these already-ranked 20 filenames, without recomputing IoU, is the obvious next step for anyone continuing the work.

## Reproducible visual review

Run `python -m experiments.render_failure_cases --dataset-root PATH` from the repository root. The script uses the historical ranking and frozen configuration, produces one panel per case with all returned stages, and does not recompute metrics or tune parameters. The actual visual categories must be recorded by the team after inspecting these panels.
