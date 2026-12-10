# Phase 3 — Hand-worked examples

These examples are small, manually checkable sanity tests for the ten NumPy implementations in `src/numpy_ops.py`. They are not a substitute for the full development-set evaluation.

Every example states its input patch, shows the arithmetic with every intermediate number, states the output that arithmetic gives, and then shows what the code actually prints for the same input. Each one ends with a one-line statement of whether the two agree. Every printed output below was produced by running the functions in `src/numpy_ops.py` at commit e2bc8fc on exactly the input patch shown above it.

## 1. 3×3 mean filter

Function: `numpy_mean_filter_reflect(image, size=3)`.

Input patch:

```text
10 20 30
40 50 60
70 80 90
```

For the center pixel, the 3×3 mean is:

```text
(10 + 20 + 30 + 40 + 50 + 60 + 70 + 80 + 90) / 9 = 50
```

With symmetric reflection at the top-left border, its neighborhood is:

```text
10 10 20
10 10 20
40 40 50
```

Its mean is 210/9 = 23.33, rounded to 23.

Expected filtered output:

```text
 23  30  37
 43  50  57
 63  70  77
```

Code output:

```text
[[23 30 37]
 [43 50 57]
 [63 70 77]]
```

The hand-worked center and corner values and the printed output agree.

## 2. Global threshold

Function: `numpy_global_threshold(image, threshold=127)`, called with T=5.

Threshold rule: output 1 when intensity is strictly less than T=5; otherwise output 0.

Input:

```text
0 4 8
3 7 9
6 2 5
```

Pixel checks: 0→1, 4→1, 8→0, 5→0.

Expected binary output:

```text
  1   1   0
  1   0   0
  0   1   0
```

Code output:

```text
[[1 1 0]
 [1 0 0]
 [0 1 0]]
```

The hand-worked values and the printed output agree. Both original examples were also compared against OpenCV in the Phase 3 verification run; maximum absolute difference was 0 for both operations.

## 3. Intersection over Union

Function: `numpy_iou_score(true_mask, pred_mask)`.

Ground-truth patch:

```text
1 1 0
0 1 0
0 0 0
```

Prediction patch:

```text
1 0 0
0 1 1
0 0 1
```

Count the pixels position by position. Ground truth has a 1 at (0,0), (0,1) and (1,1), so 3 pixels. The prediction has a 1 at (0,0), (1,1), (1,2) and (2,2), so 4 pixels. Both are 1 at (0,0) and (1,1), so the intersection is 2 pixels. The union is 3 + 4 − 2 = 5 pixels.

```text
IoU = |A ∩ B| / |A ∪ B| = 2 / 5 = 0.4
```

The code also defines two empty masks as a perfect match: with union 0 it returns 1.0.

Expected value: 0.4, and 1.0 for the two-empty-mask case.

Code output:

```text
0.4
1.0
```

The hand-worked 2/5 and the printed 0.4 agree, and the empty case agrees with 1.0.

## 4. Negative

Function: `numpy_negative(image)`.

Input patch:

```text
  0  10  50
100 127 200
250 255  33
```

Each pixel becomes 255 − value:

```text
255 −   0 = 255
255 −  10 = 245
255 −  50 = 205
255 − 100 = 155
255 − 127 = 128
255 − 200 =  55
255 − 250 =   5
255 − 255 =   0
255 −  33 = 222
```

Expected output:

```text
255 245 205
155 128  55
  5   0 222
```

Code output:

```text
[[255 245 205]
 [155 128  55]
 [  5   0 222]]
```

The hand-worked values and the printed output agree.

## 5. Contrast stretch

Function: `numpy_contrast_stretch(image)`.

Input patch:

```text
10 20 30
40 50 60
70 80 90
```

The observed minimum is 10 and the maximum is 90, so the scale factor is 255 / (90 − 10) = 255 / 80 = 3.1875. Every pixel becomes (value − 10) × 3.1875, then rounded:

```text
( 10 − 10) × 3.1875 =   0.000 →   0
( 20 − 10) × 3.1875 =  31.875 →  32
( 30 − 10) × 3.1875 =  63.750 →  64
( 40 − 10) × 3.1875 =  95.625 →  96
( 50 − 10) × 3.1875 = 127.500 → 128
( 60 − 10) × 3.1875 = 159.375 → 159
( 70 − 10) × 3.1875 = 191.250 → 191
( 80 − 10) × 3.1875 = 223.125 → 223
( 90 − 10) × 3.1875 = 255.000 → 255
```

The 127.5 case is the only halfway value. `np.rint` rounds halfway to the nearest even integer, so 127.5 becomes 128.

Expected output:

```text
  0  32  64
 96 128 159
191 223 255
```

Code output:

```text
[[  0  32  64]
 [ 96 128 159]
 [191 223 255]]
```

The hand-worked values, including the 127.5 case, and the printed output agree.

## 6. 3×3 median filter

Function: `numpy_median_filter_reflect(image, size=3)`.

Input patch:

```text
10 90 20
70 30 60
40 80 50
```

For the center pixel the neighborhood is the whole patch. Sorted: 10, 20, 30, 40, 50, 60, 70, 80, 90. The fifth of nine values is 50.

The function is named `numpy_median_filter_reflect`, but its implementation repeats the edge pixel rather than mirroring it. That is the same border handling OpenCV's median blur uses, so the examples below follow the code.

For the top-left pixel the border is handled by repeating the edge row and column, so the neighborhood is:

```text
10 10 90
10 10 90
70 70 30
```

Sorted: 10, 10, 10, 10, 30, 70, 70, 90, 90. The fifth value is 30.

For the top-middle pixel the neighborhood is:

```text
10 90 20
10 90 20
70 30 60
```

Sorted: 10, 10, 20, 20, 30, 60, 70, 90, 90. The fifth value is 30.

The same rule applied to the remaining six positions gives the full expected output:

```text
 30  30  30
 40  50  50
 40  50  50
```

Code output:

```text
[[30 30 30]
 [40 50 50]
 [40 50 50]]
```

The hand-worked 50 at the center and 30 at the top-left and top-middle pixels and the printed output agree.

## 7. 3×3 Gaussian filter

Function: `numpy_gaussian_filter_reflect(image, size=3, sigma=1.0)`.

Input patch:

```text
  0   0   0
  0 100   0
  0   0   0
```

The 1-D weights are exp(−x² / (2 × 1²)) for x = −1, 0, 1: 0.6065306597, 1, 0.6065306597. Their sum is 2.2130613194, so the normalized weights are:

```text
0.6065306597 / 2.2130613194 = 0.2740686191
1.0000000000 / 2.2130613194 = 0.4518627619
0.6065306597 / 2.2130613194 = 0.2740686191
```

The filter is applied separably, first across each row, then down each column, so a corner weight is 0.2740686191² = 0.0751136080 and the center weight is 0.4518627619² = 0.2041799556.

Horizontal pass, row 1, whose column-padded form is 0, 0, 100, 0, 0:

```text
0.2740686191 ×   0 + 0.4518627619 × 100 + 0.2740686191 ×   0 = 45.18627619
0.2740686191 ×   0 + 0.4518627619 ×   0 + 0.2740686191 × 100 = 27.40686191
```

Rows 0 and 2 are all zero, so their horizontal pass is 0 everywhere.

Center pixel: the vertical window over column 1 is 0, 45.18627619, 0:

```text
0.2740686191 × 0 + 0.4518627619 × 45.18627619 + 0.2740686191 × 0 = 20.41799556 → 20
```

Top-left pixel: the row above row 0 is row 0 again, so the vertical window over column 0 is 0, 0, 27.40686191:

```text
0.2740686191 × 0 + 0.4518627619 × 0 + 0.2740686191 × 27.40686191 = 7.51136080 → 8
```

Expected output, applying the same two passes at the remaining seven positions:

```text
  8  12   8
 12  20  12
  8  12   8
```

Code output:

```text
[[ 8 12  8]
 [12 20 12]
 [ 8 12  8]]
```

The hand-worked 20 at the center and 8 at the top-left corner and the printed output agree.

## 8. Sobel gradient magnitude

Function: `numpy_sobel_magnitude(image)`.

Input patch:

```text
10 10 10
10 50 10
10 10 10
```

The two 3×3 kernels are:

```text
gx:  -1  0  1     gy:  -1  -2  -1
     -2  0  2           0   0   0
     -1  0  1           1   2   1
```

Borders are handled by symmetric reflection, so the top-left neighborhood is:

```text
10 10 10
10 10 10
10 10 50
```

Top-left pixel:

```text
gx = (−1)(10) + (0)(10) + (1)(10) + (−2)(10) + (0)(10) + (2)(10) + (−1)(10) + (0)(10) + (1)(50)
   = 0 + 0 + 40 = 40
gy = (−1)(10) + (−2)(10) + (−1)(10) + (0)(10) + (0)(10) + (0)(10) + (1)(10) + (2)(10) + (1)(50)
   = −40 + 80 = 40
magnitude = sqrt(40² + 40²) = sqrt(3200) = 56.5685
```

Center pixel, whose neighborhood is the patch itself:

```text
gx = (−10 + 10) + (−20 + 20) + (−10 + 10) = 0
gy = (−10 − 20 − 10) + (10 + 20 + 10) = 0
magnitude = sqrt(0² + 0²) = 0
```

Expected magnitude, applying the same two convolutions at the remaining seven positions:

```text
56.5685 80.0000 56.5685
80.0000 0.0000 80.0000
56.5685 80.0000 56.5685
```

Code output:

```text
[[56.56854249 80.         56.56854249]
 [80.          0.         80.        ]
 [56.56854249 80.         56.56854249]]
```

The hand-worked 40√2 at the top-left corner and 0 at the center and the printed output agree. The code returns the magnitude as floating point, so it prints full precision.

## 9. Binary dilation

Function: `numpy_dilate(mask, kernel)`.

Input mask:

```text
0 0 0
0 1 0
0 0 0
```

Structuring element (a plus, 3×3):

```text
0 1 0
1 1 1
0 1 0
```

Outside the mask is treated as background, 0. The center pixel keeps its value if any active element cell over it is 1; the center cell is 1, so the output is 1. The top-left pixel is tested against its own cell, the cell above (outside, 0), the cell to the left (outside, 0), the cell to the right (0) and the cell below (0), so the output is 0. The top-middle pixel has the cell below it set to 1, so its output is 1.

Expected output:

```text
  0   1   0
  1   1   1
  0   1   0
```

Code output:

```text
[[0 1 0]
 [1 1 1]
 [0 1 0]]
```

The hand-worked 1 at the center, 0 at the top-left and 1 at the top-middle and the printed output agree.

## 10. Binary erosion

Function: `numpy_erode(mask, kernel)`.

Input mask:

```text
1 1 1
1 1 1
1 0 1
```

Structuring element (full 3×3):

```text
1 1 1
1 1 1
1 1 1
```

Outside the mask is treated as foreground, 1, so a pixel survives only if all eight neighbors and the pixel itself are 1. The center pixel sees the whole patch, which contains the 0 at (2,1), so its output is 0. The top-left pixel sees itself and its neighbors, all 1, so its output is 1. Every pixel in the middle and bottom rows has the 0 at (2,1) somewhere in its 3×3 window, so the whole of rows 1 and 2 is 0.

Expected output:

```text
  1   1   1
  0   0   0
  0   0   0
```

Code output:

```text
[[1 1 1]
 [0 0 0]
 [0 0 0]]
```

The hand-worked 0 at the center and 1 at the top-left corner and the printed output agree.

## Summary

All ten examples were checked against the code at commit e2bc8fc: the hand-worked value and the printed output agree in every case, with no exception. The expected arrays in this document were also recomputed by an independent loop-based implementation of the same formulas, written separately from `src/numpy_ops.py`, and it produced the same result for all ten operations.
