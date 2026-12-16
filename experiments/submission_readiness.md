# Submission readiness audit

This checklist reflects the files currently committed in this repository. It distinguishes repository evidence from work that still requires the original dataset, a local run, or confirmation by the team.

## Verified from repository contents

- [x] Five project members are listed consistently in the README, technical report and speaker plan.
- [x] Fixed split manifests are present: 311 development pairs and 134 held-out test pairs.
- [x] The final configuration file identifies Pipeline B with median kernel 7.
- [x] Historical held-out test summary is recorded for 134 images: mean IoU 0.194552, sample standard deviation 0.097079, precision 0.218888 and recall 0.707136.
- [x] The report explicitly acknowledges that the fixed global-threshold baseline is stronger than the selected Pipeline B.
- [x] A renderer exists for the historical 20 worst test cases and does not retune or recompute the ranking.

## Still pending — do not claim complete

- [ ] Run both commands in `experiments/experiment_run_checklist.md` against the actual raw dataset and commit all four resulting CSVs. Expected dimensions should be checked: noise robustness = 311 images × 2 noise types × 3 levels × 3 seeds = 5,598 rows; restoration comparison = 311 × 2 × 3 × 3 × 3 filters = 16,794 rows. Summary files should contain 6 noise groups and 18 restoration groups respectively.
- [ ] Generate the 20 failure panels with `python -m experiments.render_failure_cases --dataset-root PATH`, inspect every panel and stage, and record only visually confirmed categories. The PNGs are not currently present in the repository.
- [ ] Run `python -m unittest discover -s tests -v` on the current branch and retain the final successful GitHub Actions run. Do not rely on an older green run.
- [ ] Verify the ten NumPy operations against their reference implementations. The committed `numpy_verification_phase3.csv` currently documents only two operations. Every member must personally demonstrate their assigned operations and experiment; the assignment matrix is a proposed mapping, not proof of authorship.
- [ ] Test the Streamlit deployment and local clean-machine setup using the downloaded dataset and at least one previously unseen image. Confirm the displayed mask, download, and measurements.
- [ ] Regenerate `report/technical_report.pdf` and `report/Presentation.pptx` from the reviewed Markdown sources. The existing PDF and PPTX are binary exports and were not changed by this documentation-only update.
- [ ] Open the generated PDF and slides to check page count, figure readability, references, names, metrics, slide timing and consistency with the report.
- [ ] Confirm each member's actual contribution and that every member can explain their work. Do not infer authorship from the assignment table or shared code.

## Result integrity rules

- Keep `development_set.csv` and `test_set.csv` unchanged.
- Use development data only for any new parameter selection.
- Do not tune against the held-out test set or present a new test score unless a new frozen evaluation protocol is explicitly approved.
- Keep the historical results labelled as historical results.
- Do not describe the crack-area percentage as physical crack width or structural safety.
- Disclose AI-assisted maintenance in accordance with the course rules and ensure the students understand and verify every submitted change.

## Current decision

**Not yet submission-ready.** The repository contains useful code, historical evaluation evidence and preparation materials, but controlled-noise outputs, visual failure panels, current CI confirmation, individual NumPy evidence, live-demo verification and synchronized PDF/PPTX exports remain outstanding.
