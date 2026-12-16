# Ten-minute presentation speaker plan

Every team member speaks. Use the actual saved dataset examples and plots from the notebooks; do not create illustrative predictions that look like measured output.

| Speaker | Slides | Time | Responsibility |
|---|---:|---:|---|
| Nousiba Adel | 1–2 | 2:00 | Problem, dataset, fixed split and baseline setup |
| Nada Elshahat | 3–4 | 2:00 | Image analysis, enhancement operations and baseline results |
| Maryam Yasser | 5–6 | 2:00 | Restoration/frequency processing, three pipelines and experiment design |
| Mariam Emad | 7–8 | 2:00 | Segmentation/thresholding, final results and failure evidence |
| Yasmin Salah | 9–10 | 2:00 | Morphology/evaluation, live demo, limitations and conclusion |

## Slide-by-slide cues

1. **Title and task:** crack-pixel segmentation with classical image processing; no trained neural network.
2. **Dataset and baselines:** 445 pairs, 311 development and 134 held-out test; explain why the fixed threshold baseline matters.
3. **Image analysis and metrics:** show one real RGB image and its ground-truth mask; define IoU, precision and recall.
4. **Enhancement:** explain contrast stretching, histogram equalization and smoothing; tie each to a visible image change.
5. **Pipelines:** show the actual A/B/C flow diagram and intermediate stages.
6. **Experiments:** show kernel, frequency-cutoff, threshold, morphology and four ablation comparisons. Present noise results only after the new development-only experiment has actually run.
7. **Selection and test:** Pipeline B, median kernel 7; development IoU 0.212346; held-out test IoU 0.194552 ± 0.097079. State clearly that the fixed threshold baseline is stronger on development.
8. **Failure analysis:** show actual input/ground-truth/prediction panels for low-IoU examples. The recorded top-20 table indicates low precision and false-positive-heavy output.
9. **Demo and limits:** run the CLI on a raw image, open the saved binary mask, explain crack-pixel count and image-space percentage; state it is not a structural safety assessment.
10. **Lessons and questions:** each member names the files, two NumPy operations and one experiment they personally understand.

## Non-negotiable honesty checks

- Do not say Pipeline B beats the fixed-threshold baseline.
- Do not report noise robustness numbers until the development-only CSVs exist.
- Do not describe visual failure categories until the saved images and intermediate stages have been inspected.
- Do not claim every member authored an operation merely because the assignment matrix lists it; each person must verify and explain their own work.
