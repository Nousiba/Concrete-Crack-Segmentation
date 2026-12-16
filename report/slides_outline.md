# Final Presentation: 10-minute pitch plan

> This is a slide outline, not the deck. Every number below comes from the executed
> `notebooks/02_results.ipynb`. Where a value is marked "from cell N", copy it from that
> cell's output when building the slide. The README, the report and
> `baseline_results_dev.csv` carry the same numbers, so any of them can be used to check a
> value.

## Slide 1. Title and team (30 sec)

Concrete Crack Segmentation Using Classical Digital Image Processing. CSE281, Alamein
International University. Six team members with their verified work packages on screen. Confirm the sixth member's actual contribution with the team; do not infer it from the repository.

## Slide 2. Problem and motivation (50 sec)

Input: a real concrete-surface photograph. Output: a binary crack mask and the crack area
as a percentage of the image. Cost of a false negative: a real crack is missed. Cost of a
false positive: texture or a shadow is reported as a crack and someone inspects nothing.
State plainly that this is a course prototype, not a structural-safety assessment.

## Slide 3. Dataset and split (50 sec)

Mendeley Concrete Crack Segmentation dataset (Özgenel, CC BY 4.0). 445 matched
image/mask pairs, 311 development and 134 held-out test, fixed manifests. Images capped at
1024 px on the long side, area interpolation for images and nearest-neighbour for masks so
labels survive resizing. Show one real image beside its ground-truth mask (from the
image-analysis notebook output, not a redrawn figure).

## Slide 4. Metrics and baselines (60 sec)

IoU is the primary metric because it charges both error types; precision and recall explain
which one dominates; MSE and PSNR are for restoration only.

| Method | Development mean IoU | Held-out test mean IoU |
|---|---:|---:|
| Fixed global threshold 127 | 0.3783 | 0.3891 |
| Otsu + 3×3 opening | 0.0714 | 0.0511 |

Both splits are shown because the baselines were re-run on the test set in the final
notebook run. Say the uncomfortable part here, not at the end: the fixed threshold is the
strongest measured method in the project on both splits.

## Slide 5. Three pipelines (70 sec)

A: contrast stretch → Otsu. B: contrast stretch → median filter → adaptive threshold,
OR-ed with Sobel edges. C: contrast stretch → optional equalization → Gaussian smoothing →
frequency-domain filter → adaptive threshold → morphological refinement. Show the block
diagram with the data type and value range between stages, plus one real intermediate image
per stage from the notebook.

## Slide 6. Experiments and ablations (80 sec)

Cover the five recorded studies, each on the 311-image development split: median kernel
3/5/7, frequency cutoff D0 20/35/50, threshold method (adaptive, global 127, Otsu),
structuring element size 3/5/7 × ellipse/rect, and four single-stage ablations of Pipeline C.
Add the noise-robustness table (3 levels × 3 seeds, mean ± std) from cell 10 of the results
notebook.

Headline for this slide: removing histogram equalization from Pipeline C raised development
IoU to **0.4652**, the highest development number recorded anywhere in the project. It is an
ablation result, it was not the selected configuration, and it has no test-set number.

## Slide 7. Final selection and the test result (70 sec)

Pipeline B, median kernel 7: development mean IoU **0.2123**, standard deviation **0.1017**.
Held-out test mean IoU **0.1946** (std, precision, recall and mean time per image: copy the
full row from cell 16 output).

Then the two comparisons that decide how the project is judged:

- On the same held-out test set the fixed threshold scores **0.3891**, about double the
  selected pipeline. Pipeline B did not beat the trivial baseline.
- On development, the no-equalization ablation scored **0.4652**, also above the selected
  configuration.

Be ready to answer why B with kernel 7 was selected anyway: the selection ranking compared
Pipelines A, B and C only, so the fixed-threshold baseline and the later ablation were never
candidates in it. The honest answer is that the selection should have been revisited on
development data once those numbers existed, and it was not.## Slide 8. Failure analysis (70 sec)

Show the worst-20 table from cell 18 and the saved figures in
`experiments/notebook_outputs/failure_cases/`. Name the two or three lowest-IoU images and
their IoU values from that table. Explain the measured symptom: precision far below recall,
so the pipeline floods the mask with false positives. Group the cases into categories, name
the stage that causes the most common one, and give one concrete fix. Keep visual
observations separate from hypotheses.

## Slide 9. Live demo and limitations (50 sec)

Run `python -m src.run_pipeline path/to/image.jpg --output prediction.png` on an unseen
image, or show the Colab run. State the limits: modest test IoU, low precision, one dataset,
one camera type, and a baseline that outperforms every pipeline built here.

## Slide 10. Contributions, lessons and Q&A (40 sec)

Each member states their work package, the exact files they committed and the experiments
they ran. Close with the lesson: adding stages did not beat a single threshold, and the only
way to know that was to measure against a baseline instead of trusting the pipeline diagram.

## Defense preparation

Be ready to explain: why IoU and not accuracy; why the split is fixed and the test set is
touched once; why masks use nearest-neighbour resizing; how Otsu differs from adaptive
thresholding; what the median kernel size changes and why 7 beat 3 and 5; what the cutoff D0
means and why 20 beat 35 and 50; how opening, closing, hole filling and connected-component
filtering change a mask; why precision is low; why the fixed threshold beats all three
pipelines; why B with kernel 7 was selected over the 0.4652 ablation; how the NumPy
implementations were checked against OpenCV, including border handling; and which member
owns which file.

## Numbers to copy before building the deck

From the executed `notebooks/02_results.ipynb` only:

- cell 3: development summary, baselines and Pipelines A (0.0691), B, C (0.0842)
- cell 5: median-kernel sweep
- cell 6: frequency-cutoff sweep
- cell 8: the four ablations and the full-pipeline reference
- cell 10: noise robustness, mean ± std
- cell 12: restoration MSE and PSNR per noise type and filter
- cell 16: held-out test summary, including standard deviation, precision, recall, time
- cell 18: the worst-20 test images

The README baseline table, section 4 of the report and the root `baseline_results_dev.csv`
now carry the same baseline numbers the deck uses, so a value can be checked in any of the
three.


## Export status

This file is the editable slide outline, not the PowerPoint deck. Regenerate `report/Presentation.pptx` from the reviewed outline and current report figures/tables before submission. The existing PowerPoint is an older binary export and should not be assumed to contain these corrections.
