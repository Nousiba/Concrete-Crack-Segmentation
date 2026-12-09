"""MSE, PSNR, IoU, precision/recall and crack-area measurement."""
import numpy as np

def iou_score(true_mask, pred_mask):
    """Return the intersection over union of two binary masks."""
    a = np.asarray(true_mask).astype(bool)
    b = np.asarray(pred_mask).astype(bool)
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)

def mse(reference, estimate):
    """Return the mean squared error between two images."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(estimate, dtype=np.float64)
    return float(np.mean((a - b) ** 2))

def psnr(reference, estimate, data_range=255.0):
    """Return the peak signal-to-noise ratio in dB."""
    err = mse(reference, estimate)
    return float("inf") if err == 0 else float(10 * np.log10((data_range ** 2) / err))

def precision_recall(true_mask, pred_mask):
    """Return precision and recall of a predicted mask."""
    a, b = np.asarray(true_mask).astype(bool), np.asarray(pred_mask).astype(bool)
    tp = np.logical_and(a, b).sum()
    fp = np.logical_and(~a, b).sum()
    fn = np.logical_and(a, ~b).sum()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return precision, recall

def crack_measurement(binary_mask):
    """Return crack pixel count and crack area as a percentage."""
    mask = np.asarray(binary_mask).astype(bool)
    total = mask.size
    crack_pixels = int(mask.sum())
    return {"crack_pixels": crack_pixels,
            "crack_area_percent": 100.0 * crack_pixels / total if total else 0.0}
