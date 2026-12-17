# NumPy implementation and experiment ownership matrix

The CSE281 specification requires every team member to write at least two NumPy
implementations and report at least one experiment. The ten reference
operations in `src/numpy_ops.py` are assigned two per member, following the
work packages the team declared in the repository README.

| Member | Work package | NumPy operation 1 | NumPy operation 2 | Experiment |
|---|---|---|---|---|
| Nousiba Adel | Tech lead, repository integration, data and baseline work | Global threshold | IoU metric | Baseline comparison on the development split (fixed threshold 127, Otsu with opening) |
| Nada Elshahat | Image enhancement | Negative transform | Contrast stretching | Enhancement comparison and the median-kernel sweep |
| Maryam Yasser | Restoration and frequency-domain processing | Mean filter | Median filter | Noise and restoration study, and the cutoff sweep |
| Mariam Emad | Segmentation and thresholding | Gaussian filter | Sobel gradient magnitude | Threshold-method and structuring-element studies |
| Yasmin Salah | Morphological refinement and evaluation | Binary dilation | Binary erosion | Development and test evaluation of the three pipelines, and the failure ranking |

## Verification against the library

Every operation is checked against OpenCV where an equivalent exists, and
against a hand-checkable invariant where it does not. The two library
comparisons with a recorded maximum absolute difference are in
`experiments/numpy_verification_phase3.csv`; the rest run in
`tests/test_numpy_ops.py`.

| Operation | Reference | Result |
|---|---|---|
| Global threshold | `cv2.threshold` | Exact, max absolute difference 0 (`numpy_verification_phase3.csv` and the unit test) |
| IoU metric | No library equivalent | 1/3 and 1.0 on the known and empty cases in the unit test |
| Negative transform | `cv2.bitwise_not` | Exact |
| Contrast stretching | No library equivalent | Output spans 0 to 255 on the test image |
| Mean filter | `cv2.blur` with `BORDER_REFLECT` | Exact, max absolute difference 0 (`numpy_verification_phase3.csv` and the unit test) |
| Median filter | `cv2.medianBlur` | Exact |
| Gaussian filter | `cv2.GaussianBlur` with `BORDER_REFLECT` | Within 1 gray level, from fixed-point rounding in the library |
| Sobel gradient magnitude | `cv2.Sobel` and `cv2.magnitude` | Matches to floating-point tolerance |
| Binary dilation | `cv2.dilate` | Exact |
| Binary erosion | `cv2.erode` | Exact |

## Automated checks

Run:

```bash
python -m unittest tests.test_numpy_ops -v
```

The tests compare the NumPy implementations with OpenCV where a corresponding
operation exists. The IoU and contrast-stretch checks also include hand-checkable
invariants. Any tolerance is stated in the test itself.
