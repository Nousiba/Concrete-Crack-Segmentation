
        import cv2
import numpy as np
from scipy.ndimage import median_filter as scipy_median

def order_filter(image, size=3, mode="median"):
    pad = size // 2
    p = np.pad(image, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(p, (size, size))
    flat = windows.reshape(*image.shape, size * size)
    if mode == "median":
        out = np.median(flat, axis=-1)
    elif mode == "max":
        out = np.max(flat, axis=-1)
    elif mode == "min":
        out = np.min(flat, axis=-1)
    elif mode == "midpoint":
        out = (np.max(flat, axis=-1) + np.min(flat, axis=-1)) / 2
    elif mode == "alpha_trimmed":
        sorted_values = np.sort(flat, axis=-1)
        trim = max(1, size * size // 8)
        out = np.mean(sorted_values[..., trim:-trim], axis=-1)
    else:
        raise ValueError("Unsupported order filter")
    return np.clip(out, 0, 255).astype(np.uint8)

def restore(image, method="median", k=3):
    if method == "mean":
        return cv2.blur(image, (k, k), borderType=cv2.BORDER_REFLECT)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (k, k), 1.0,
                                borderType=cv2.BORDER_REFLECT)
    if method in {"median", "max", "min", "midpoint", "alpha_trimmed"}:
        return order_filter(image, k, method)
    raise ValueError(f"Unknown restoration method: {method}")
