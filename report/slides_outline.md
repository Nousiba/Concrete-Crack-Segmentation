# Final Presentation — 10-minute pitch plan

> This is a slide outline, not the required final slide deck. Build the final deck using actual images and plots exported from the notebooks. Every member must speak.

## Slide 1 — Title and team (30 sec)
Concrete Crack Segmentation Using Classical Digital Image Processing. CSE281, Alamein International University. Show the five team members and their assigned work packages.

## Slide 2 — Problem and motivation (50 sec)
Input: real concrete-surface photograph. Output: binary crack mask and crack-area percentage. Explain the cost of false negatives (missed crack pixels) and false positives (unnecessary flagged regions). State that the prototype is not a structural-safety assessment tool.

## Slide 3 — Dataset and split (50 sec)
Mendeley Concrete Crack Segmentation dataset by Çağlar Fırat Özgenel. Show one actual image beside its ground-truth mask. Explain the 445 matched pairs: 311 development and 134 held-out test. Mention consistent image/mask resizing and nearest-neighbour mask interpolation.

## Slide 4 — Metrics and baselines (60 sec)
Explain IoU, precision and recall. Show the two development baselines: fixed threshold 127 (IoU 0.447207) and Otsu + 3×3 opening (IoU 0.062788). Explain why the fixed threshold is an important reference point.

## Slide 5 — Three pipelines (70 sec)
Diagram A: contrast stretch → Otsu. B: contrast stretch → median → adaptive threshold + Sobel. C: contrast stretch → optional equalization → Gaussian smoothing → frequency filter → adaptive threshold → morphology. Show actual intermediate images from the Phase 3 notebook.

## Slide 6 — Experiments and ablations (80 sec)
Show kernel sweep 3/5/7, frequency cutoff 20/35/50, threshold comparison, morphology sizes/shapes and four C ablations. Include noise robustness results only after running the notebook's final noise experiment. Highlight that removing equalization raised Pipeline C development IoU to 0.465223, but this is an ablation result and not the selected final method.

## Slide 7 — Final selection and test result (70 sec)
Selection among Pipelines A/B/C: Pipeline B, median kernel 7, development mean IoU 0.212346. Held-out test: mean IoU 0.194552 ± 0.097079, precision 0.218888, recall 0.707136, mean time 0.065874 s/image. Explicitly state that the fixed-threshold baseline scored 0.447207 on development data, so Pipeline B did not outperform the baseline.

## Slide 8 — Failure analysis (70 sec)
Show actual lowest-IoU examples from the notebook, including 032.jpg (0.020183) and 031.jpg (0.020848). Explain the measured symptom: low precision relative to recall, hence many false positives. Show intermediate stages for representative failures and distinguish visual observations from hypotheses.

## Slide 9 — Live demo and limitations (50 sec)
Run `python -m src.run_pipeline path/to/image.jpg --output prediction.png` or the Colab demo. Explain that the method is classical, not learned. Acknowledge modest test IoU, low precision and the need to suppress texture/edge false positives.

## Slide 10 — Contributions, lessons and Q&A (40 sec)
Each member states their assigned package, exact files and experiments they personally completed. Close with the main lesson: more stages do not automatically improve segmentation; compare against simple baselines and validate every choice on development data.

## Defense preparation

Be ready to explain: why IoU; why the split is fixed; why masks use nearest-neighbour resizing; how Otsu differs from adaptive thresholding; what the median kernel changes; what a frequency cutoff means; how opening/closing and connected components affect masks; why precision is low; why the fixed threshold beats the current pipelines; why the test set must not be used for tuning; and how the NumPy implementations were checked.
