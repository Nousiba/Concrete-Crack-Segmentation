# Individual defense preparation

Each member should be able to explain their assigned code without reading the notebook.

## Shared questions

1. Why is IoU the primary segmentation metric, and how do FP and FN affect it?
2. Why must the development and held-out test sets remain separate?
3. Why is nearest-neighbour interpolation used for masks?
4. Why does a more complex pipeline not automatically outperform a simple baseline?
5. What does the low test precision tell us about the selected pipeline?
6. What would be a valid next experiment, and which split may be used to tune it?
7. What does a frequency cutoff control?
8. How do opening, closing, hole filling and connected-component filtering change a binary mask?
9. What is the difference between Gaussian noise and salt-and-pepper noise?
10. How are MSE and PSNR interpreted in restoration experiments?

## Member-specific focus

- **Nousiba Adel:** split manifests, pair loading, baseline construction, global threshold and IoU.
- **Nada Elshahat:** negative transform, contrast stretching, histogram equalization, spatial filters.
- **Maryam Yasser:** mean/median/Gaussian restoration, noise models, DFT and frequency masks.
- **Mariam Emad:** Otsu/global/adaptive thresholding, Sobel magnitude, why edge union creates false positives.
- **Yasmin Salah:** structuring elements, dilation/erosion, opening/closing, hole filling, connected components and failure metrics.

## Questions this repository is likely to raise

- Why was Pipeline B frozen when C without equalization scored 0.4652? The ranking covered the default pipelines and two sweeps, not the ablations. It was a procedure error, stated in Section VI of the report.
- Why does the first notebook show a baseline of 0.4472? It used an earlier split.
- Why does salt-and-pepper noise not hurt Pipeline B? The extreme pixels fix the range, so the contrast stretch no longer amplifies texture.
- Why does Otsu fail? Cracks are about 1.4% of the pixels, so Otsu splits the background.

## Practical defense rule

For every claimed experiment, state the changed factor, fixed factors, split, metric, observed result and conclusion. If an experiment has not been run, say so directly.
