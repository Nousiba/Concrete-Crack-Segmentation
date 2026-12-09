# Experiment plan and logging protocol

All parameter selection must use the development set only. Keep the held-out test set untouched until the final configuration is frozen.

## Required controlled studies
- Smoothing kernel size: 3, 5, 7.
- Frequency cutoff D0: 15, 30, 60 pixels.
- Thresholding: fixed global (127), Otsu, adaptive Gaussian.
- Structuring element: sizes 3, 5, 7 and shapes rectangle, cross, ellipse.
- Ablations (at least four): enhancement on/off; spatial Gaussian vs frequency Gaussian smoothing; fixed vs Otsu vs adaptive threshold; morphology on/off; optionally mean vs median under salt-and-pepper noise.
- Robustness: Gaussian, salt-and-pepper and speckle noise at three documented levels and three fixed seeds (42, 123, 2026).

Every run must append run_id, date, author, pipeline, stage, method, parameters, seed, processing time and development metric to experiment_log.csv. Do not write invented or estimated metric values. Record only completed runs.

## Interpretation
Report intermediate images for representative runs. Discuss over-smoothing, lost thin cracks, merged regions, uneven illumination and false positives from concrete texture. A pipeline that loses to a baseline must be reported honestly and explained.
