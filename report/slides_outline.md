# Final Presentation — Slide Source / 10-minute pitch plan

> Build the final slide deck from this outline. Keep the pitch to 10 minutes, make sure every team member speaks, and use actual exported images/plots from the notebooks rather than decorative or fabricated examples.

## Slide 1 — Title and team (30 sec)
Concrete Crack Segmentation Using Classical Digital Image Processing. CSE281, Alamein International University. Show team members and work packages.

## Slide 2 — Problem and motivation (50 sec)
Input: real concrete surface photograph. Output: binary crack mask and crack-area percentage. Explain the cost of false negatives (missed cracks) and false positives (unnecessary flagged regions).

## Slide 3 — Dataset and split (50 sec)
Mendeley Concrete Crack Segmentation dataset by Çağlar Fırat Özgenel. 445 matched pairs: 311 development and 134 test. Show one real image beside its ground-truth mask. Mention consistent image/mask resizing.

## Slide 4 — Metrics and baselines (60 sec)
Explain IoU, precision and recall. Show the two development baselines: fixed threshold 127 (IoU 0.4472) and Otsu + 3×3 opening (IoU 0.0628). Explain why the trivial fixed threshold is a meaningful benchmark.

## Slide 5 — Three pipelines (70 sec)
Diagram A: contrast stretch → Otsu. B: contrast stretch → median → adaptive threshold + Sobel. C: contrast stretch → optional equalization → Gaussian smoothing → frequency filter → adaptive threshold → morphology. Show actual intermediate images from the Phase 3 notebook.

## Slide 6 — Experiments and ablations (80 sec)
Show kernel sweep 3/5/7, frequency cutoff 20/35/50, threshold comparison, morphology sizes/shapes and four C ablations. Highlight that removing equalization raised Pipeline C development IoU to 0.4652, but this is an ablation result and not the final selected configuration.

## Slide 7 — Final selection and test result (70 sec)
Selection made on development only: Pipeline B, median kernel 7, development mean IoU 0.212346. Held-out test: mean IoU 0.194552 ± 0.097079, precision 0.218888, recall 0.707136, mean time 0.065874 s/image.

## Slide 8 — Failure analysis (70 sec)
Show the lowest-IoU examples from the notebook, including 032.jpg (0.0202) and 031.jpg (0.0208). Explain the measured symptom: low precision relative to recall, hence many false positives. Show intermediate stages for representative failures and distinguish visual observations from hypotheses.

## Slide 9 — Live demo and limitations (50 sec)
Run `python -m src.run_pipeline path/to/image.jpg --output prediction.png` or the notebook demo. Explain that the model is classical, not learned. Acknowledge modest test IoU and the need to suppress texture/edge false positives.

## Slide 10 — Contributions, lessons and Q&A (40 sec)
Each member states their package, files and experiment. Close with the main lesson: more stages do not automatically improve segmentation; stage choices must be validated on development data and reported honestly.

## Defense preparation
Be ready to explain: why IoU; why the split is fixed; why the mask uses nearest-neighbour resizing; how Otsu differs from adaptive thresholding; what the median kernel changes; what the frequency cutoff means; how opening/closing and connected components affect masks; why precision is low; why the test set must not be used for tuning; and how the NumPy implementations were checked.
