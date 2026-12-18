# Final submission review

## Verified maintenance changes
- Corrected uint8 overflow in midpoint filtering and empty alpha-trimmed window.
- Unified image resizing for dataset pairs and the CLI.
- Added regression tests, explicit pipeline configurations and deployment dependencies.
- GitHub Actions run 48616809606 passed all 32 tests on the preceding code revision.

## Historical result interpretation
Pipeline B was selected in the original restricted ranking (development IoU 0.212346). Pipeline C without equalization recorded 0.465223; the fixed threshold recorded 0.378255. The historical test scores remain unchanged. Do not use the test set to choose a replacement configuration.

## Satisfied since this review was written

- Report PDF and slides. `report/technical_report.pdf` was replaced on 18 December 2026 with a nine-page version, and the ten-page file this review refers to is no longer in the repository. `report/Presentation.pptx` was updated the same day. `report/technical_report.md` is older than both, so the PDF is the authoritative report text and the Markdown is the historical one.
- Merge and tag. The maintenance work landed through pull requests #6 to #10 and `v1.0` was moved to the final commit; `v1.0` and `main` are the same commit (e31f4b5 at the time of writing). The Python tests passed on both merge commits, runs 50348968192 and 50349194439.
- Failure panels. The 20 worst cases are rendered and committed in `experiments/failure_examples/` together with `stage_metrics.csv`, and `experiments/failure_categories.csv` records one visual category per case.
- Archived experiment records. The noise and restoration records are committed in `experiments/archived_results/`, and `experiments/restore_archived_results.py` still extracts the rest from `experiments-20261204T164921Z-1-001.zip`.
- Live app. The demo URL in the README served the application when it was opened on 18 December 2026, after being woken from inactivity.
- Dataset setup. `data/download_dataset.py` unpacks a manually downloaded archive, reports the rgb/BW pairs and prints the manual steps, and `experiments/verify_numpy_ops.py` regenerates the NumPy verification table.

## Still outstanding

- Exact authors and seeds of the original runs. `experiments/experiment_log.csv` names the member whose declared work package each row belongs to, which is not the same thing as a record of who ran it, and its eleven rows carry no seed because those runs draw no random sample. The noise runs that do draw samples record their seed on every row in `experiments/archived_results/restoration_noise_results.csv`. Anything beyond that cannot be established from the repository and must not be guessed.
- Failure categories against the report. `experiments/failure_categories.csv` uses four categories, while Section VIII of the report groups the same 20 images into three with a different membership. The two have not been reconciled, and reconciling them needs someone to look at the committed panels.
- Comparisons that were never run. The ideal and Butterworth filters against the Gaussian one, and the other comparisons the report lists as unrecorded, still have no result. If they are claimed, they must be run on development data only.
- Individual commits per member. The assignment is recorded in `experiments/numpy_assignment_matrix.md`, but the commit history does not show every member committing their own work package, and the course asks for that.
- Testing the app on a previously unseen image. The app is live, but nothing in the repository records a run on an image outside the dataset.
- AI-assistance declaration. AI assistance was used for this maintenance work and Section 8 of the course specification asks for a declaration of it. The submitted PDF and deck carry none.
