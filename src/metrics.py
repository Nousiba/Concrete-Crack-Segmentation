"""Pixel and region metrics used to score segmentation and restoration results.

Work package: morphological refinement and evaluation.
"""

import numpy as np
def iou_score(true_mask, pred_mask):
    """Score one prediction against a ground-truth mask.

    Takes two 2-D masks of the same shape, as 0/1, boolean or any numeric
    array; every non-zero pixel counts as foreground.
    Returns the Intersection over Union as a float in [0, 1]. Two empty masks
    count as a perfect match and score 1.0.
    """
    a = np.asarray(true_mask).astype(bool)
    b = np.asarray(pred_mask).astype(bool)
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)

def mse(reference, estimate):
    """Mean squared error between two images.

    Takes two arrays of the same shape, cast to float64 before differencing.
    Returns the mean of the squared per-pixel differences as a float.
    """
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(estimate, dtype=np.float64)
    return float(np.mean((a - b) ** 2))

def psnr(reference, estimate, data_range=255.0):
    """Peak signal-to-noise ratio in decibels.

    Takes two arrays of the same shape and the peak value of the data range
    (255.0 for 8-bit images). Returns 10*log10(data_range**2 / MSE) as a float,
    and float("inf") when the two images are identical.
    """
    err = mse(reference, estimate)
    return float("inf") if err == 0 else float(10 * np.log10((data_range ** 2) / err))

def precision_recall(true_mask, pred_mask):
    """Pixel-level precision and recall for one prediction.

    Takes two 2-D masks of the same shape, as 0/1, boolean or any numeric
    array. Returns a (precision, recall) tuple of floats; a ratio whose
    denominator is zero is reported as 0.0 rather than raising.
    """
    a, b = np.asarray(true_mask).astype(bool), np.asarray(pred_mask).astype(bool)
    tp = np.logical_and(a, b).sum()
    fp = np.logical_and(~a, b).sum()
    fn = np.logical_and(a, ~b).sum()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return precision, recall

def crack_measurement(binary_mask):
    """Crack pixel count and crack area percentage for one binary mask.

    Takes a 2-D binary mask of any numeric type. Returns a dict with
    "crack_pixels" (int) and "crack_area_percent" (float, crack pixels as a
    percentage of all pixels).
    """
    mask = np.asarray(binary_mask).astype(bool)
    total = mask.size
    crack_pixels = int(mask.sum())
    return {"crack_pixels": crack_pixels,
            "crack_area_percent": 100.0 * crack_pixels / total if total else 0.0}
