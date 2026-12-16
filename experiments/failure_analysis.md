# Failure analysis: the 20 worst test images

Pipeline B with median kernel 7. Figures with every stage are in `failure_examples/`, numbers per image in `failure_categories.csv`.

All 20 are over-segmentations: mean precision 0.068, mean recall 0.712.

| Surface | Images | Mean IoU | False positives added by Sobel | Cause |
|---|---|---:|---:|---|
| Fine pore texture | 094, 478, 047, 571, 585, 048, 097, 095, 049, 546, 583, 034 | 0.0802 | 2.0% | The adaptive threshold marks every small dark pore |
| Stained or patchy | 027, 018, 025, 286, 051 | 0.0427 | 33.4% | Stain borders are locally dark and have strong gradients |
| Smooth, low contrast | 032, 031 | 0.0205 | 91.3% | Sobel is normalized per image, so weak texture becomes edges |
| Dark streaks | 084 | 0.0968 | 1.1% | Streaks look like cracks in width and darkness |

The categories were assigned by looking at the saved figures. The pixel counts are measured.

Over the 20 images the adaptive threshold gives 1,397,075 false-positive pixels (73.2%) and the Sobel union adds 512,520 (26.8%). In 286 and 047 the ground truth also has a wide spalled area whose interior is missed.

**Most common failure:** pores marked by the adaptive threshold. **Fix:** remove small connected components after the union (`component_min_area`). **Second fix, for smooth surfaces:** keep a Sobel pixel only near the adaptive mask (`edge_mode: gated`). Both are in the development ranking of `src/study_cli.py`. Because the ideas came from test images, a later test score for them would be slightly optimistic.
