# Phase 3 — Hand-worked examples

These examples are small, manually checkable sanity tests for the two NumPy implementations. They are not a substitute for the full development-set evaluation.

## 1. 3×3 mean filter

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
23 30 37
43 50 57
63 70 77
```

## 2. Global threshold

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
1 1 0
1 0 0
0 1 0
```

Both expected outputs were compared against OpenCV in the Phase 3 verification run; maximum absolute difference was 0 for both operations.
