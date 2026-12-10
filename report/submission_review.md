# Final submission review

## Verified maintenance changes
- Corrected uint8 overflow in midpoint filtering and empty alpha-trimmed window.
- Unified image resizing for dataset pairs and the CLI.
- Added regression tests, explicit pipeline configurations and deployment dependencies.
- GitHub Actions run 48616809606 passed all 32 tests on the preceding code revision.

## Historical result interpretation
Pipeline B was selected in the original restricted ranking (development IoU 0.212346). Pipeline C without equalization recorded 0.465223; the fixed threshold recorded 0.378255. The historical test scores remain unchanged. Do not use the test set to choose a replacement configuration.

## Required team actions before submission
- Recover the archived raw experiment records with the extraction script. Verify exact authors, seeds and missing timings from original records; never guess these fields.
- Render the previously ranked 20 failure cases with the supplied script and inspect every stage, categorize failures, and document observed evidence.
- Run required missing comparisons on development data only. Do not claim unexecuted results.
- Confirm the actual two NumPy implementations and one experiment per member, with meaningful individual commits.
- Synchronize the report PDF and slides with the corrected Markdown. The original binary documents remain in the repository and have not been revised by this pass.
- Test the live app on previously unseen images and ensure the dataset download and setup are reproducible.
- After team review and CI, merge the maintenance PR and move v1.0 to the final approved commit.

AI coding assistance was used for this maintenance review. Students must understand and verify the changes and disclose the assistance in the submitted report.
