"""Spatial restoration filters and controlled-noise comparisons."""
import cv2
import numpy as np


def order_filter(image, size=3, mode="median"):
    """Apply a local order-statistic filter with reflected borders."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if image.ndim != 2:
        raise ValueError("order_filter expects a 2D grayscale image")

    pad = size // 2
    padded = np.pad(image, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size)
    )
    flat = windows.reshape(*image.shape, size * size)

    if mode == "median":
        output = np.median(flat, axis=-1)
    elif mode == "max":
        output = np.max(flat, axis=-1)
    elif mode == "min":
        output = np.min(flat, axis=-1)
    elif mode == "midpoint":
        output = (np.max(flat, axis=-1).astype(np.float64)
                  + np.min(flat, axis=-1).astype(np.float64)) / 2
    elif mode == "alpha_trimmed":
        sorted_values = np.sort(flat, axis=-1)
        trim = min(max(1, size * size // 8), (size * size - 1) // 2)
        kept = sorted_values[..., trim:-trim] if trim else sorted_values
        output = np.mean(kept, axis=-1)
    else:
        raise ValueError(f"Unsupported order filter: {mode}")

    return np.clip(output, 0, 255).astype(np.uint8)


def restore(image, method="median", k=3):
    """Dispatch to one of the implemented spatial restoration filters."""
    if k < 1 or k % 2 == 0:
        raise ValueError("k must be a positive odd integer")
    if method == "mean":
        return cv2.blur(image, (k, k), borderType=cv2.BORDER_REFLECT)
    if method == "gaussian":
        return cv2.GaussianBlur(
            image, (k, k), 1.0, borderType=cv2.BORDER_REFLECT
        )
    if method in {"median", "max", "min", "midpoint", "alpha_trimmed"}:
        return order_filter(image, k, method)
    raise ValueError(f"Unknown restoration method: {method}")
       
