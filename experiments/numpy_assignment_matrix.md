# NumPy implementation and experiment ownership matrix

The CSE281 specification requires every team member to write at least two NumPy
implementations and report at least one experiment. The repository previously
contained only two verified operations. The following ten reference operations
are now implemented in `src/numpy_ops.py`; each team member must personally run,
understand, and defend their assigned pair before the contribution is marked
complete.

| Member | Work package | NumPy operation 1 | NumPy operation 2 | Evidence to retain |
|---|---|---|---|---|
| Nousiba Adel | Data and baselines | Global threshold | IoU metric | Hand-worked arrays and baseline comparison |
| Nada Elshahat | Enhancement | Negative transform | Contrast stretching | Before/after histogram and range check |
| Maryam Yasser | Restoration/frequency | Mean filter | Median filter | OpenCV comparison and noise-restoration experiment |
| Mariam Emad | Segmentation/thresholding | Gaussian filter | Sobel gradient magnitude | OpenCV comparison and threshold/edge experiment |
| Yasmin Salah | Morphology/evaluation | Binary dilation | Binary erosion | Structuring-element examples and mask comparison |

## Important authorship note

The implementations are shared reference code prepared for team verification.
This table is a proposed evidence mapping, not proof that each named member
personally authored or tested the functions. Each member must execute the tests,
understand the implementation, record one experiment they actually performed,
and correct the attribution if the team's real work differs.

## Automated checks

Run:

```bash
python -m unittest tests.test_numpy_ops -v
```

The tests compare the NumPy implementations with OpenCV where a corresponding
operation exists. The IoU and contrast-stretch checks also include hand-checkable
invariants. Any tolerance is stated in the test itself.
