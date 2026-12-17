"""Small, explicit NumPy implementations for CSE281 verification.

These functions are educational reference implementations. Production pipelines
continue to use the tested OpenCV/SciPy implementations in the other modules.
All image operations expect 2-D grayscale arrays unless noted otherwise.
"""
import numpy as np


def numpy_global_threshold(image, threshold=127):
    """Return 1 for pixels strictly below threshold, otherwise 0."""
    return (np.asarray(image) < threshold).astype(np.uint8)


def numpy_iou_score(true_mask, pred_mask):
    """Intersection over Union; two empty masks are defined as a perfect match."""
    truth = np.asarray(true_mask).astype(bool)
    prediction = np.asarray(pred_mask).astype(bool)
    if truth.shape != prediction.shape:
        raise ValueError("Masks must have identical shapes")
    union = np.logical_or(truth, prediction).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(truth, prediction).sum() / union)


def numpy_negative(image):
    """Return the photographic negative for an 8-bit grayscale image."""
    values = np.asarray(image)
    return (255 - values.astype(np.int16)).astype(np.uint8)


def numpy_contrast_stretch(image):
    """Linearly map the observed minimum and maximum to 0 and 255."""
    values = np.asarray(image, dtype=np.float64)
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.asarray(image).copy()
    scaled = (values - low) * (255.0 / (high - low))
    return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8)


def _reflect_windows(image, size):
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Expected a 2-D grayscale image")
    if size < 1 or size % 2 == 0:
        raise ValueError("Window size must be a positive odd integer")
    pad = size // 2
    padded = np.pad(values, ((pad, pad), (pad, pad)), mode="symmetric")
    return np.lib.stride_tricks.sliding_window_view(
        padded, (size, size)
    )


def numpy_mean_filter_reflect(image, size=3):
    """Box filter with OpenCV BORDER_REFLECT-equivalent symmetric padding."""
    windows = _reflect_windows(image, size)
    return np.rint(windows.mean(axis=(-2, -1))).clip(0, 255).astype(np.uint8)


def numpy_median_filter_reflect(image, size=3):
    """Median filter that replicates the border pixel (edge padding).

    The padding is ``mode="edge"``, so the border pixel is repeated rather than
    mirrored; the report's NumPy comparison table records this operation as
    "replicate". The ``_reflect`` suffix is kept because the tests, the Phase 3
    notebook and the hand-worked examples import this name. The mean and
    Gaussian reference filters beside it do use symmetric reflection.
    """
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or size < 1 or size % 2 == 0:
        raise ValueError("Expected a 2-D image and a positive odd window size")
    pad = size // 2
    padded = np.pad(values, ((pad, pad), (pad, pad)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size)
    )
    return np.median(windows, axis=(-2, -1)).clip(0, 255).astype(np.uint8)


def numpy_gaussian_filter_reflect(image, size=3, sigma=1.0):
    """Separable Gaussian smoothing implemented with NumPy window operations."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    _reflect_windows(image, size)  # validates dimensions and odd window size
    radius = size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(coordinates ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    values = np.asarray(image, dtype=np.float64)
    pad = radius
    horizontal = np.pad(values, ((0, 0), (pad, pad)), mode="symmetric")
    horizontal_windows = np.lib.stride_tricks.sliding_window_view(
        horizontal, size, axis=1
    )
    first_pass = np.einsum("ijk,k->ij", horizontal_windows, kernel)
    vertical = np.pad(first_pass, ((pad, pad), (0, 0)), mode="symmetric")
    vertical_windows = np.lib.stride_tricks.sliding_window_view(
        vertical, size, axis=0
    )
    result = np.einsum("ijk,k->ij", vertical_windows, kernel)
    return np.rint(result).clip(0, 255).astype(np.uint8)


def numpy_sobel_magnitude(image):
    """Compute 3x3 Sobel gradient magnitude using reflected borders."""
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Expected a 2-D grayscale image")
    padded = np.pad(values, 1, mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gx = np.einsum("ijkl,kl->ij", windows, kernel_x)
    gy = np.einsum("ijkl,kl->ij", windows, kernel_y)
    return np.hypot(gx, gy)


def _binary_windows(mask, kernel):
    values = (np.asarray(mask) > 0).astype(np.uint8)
    structure = (np.asarray(kernel) > 0)
    if values.ndim != 2 or structure.ndim != 2:
        raise ValueError("Mask and structuring element must be 2-D")
    if not structure.any():
        raise ValueError("Structuring element must contain at least one active cell")
    kh, kw = structure.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Structuring element dimensions must be odd")
    py, px = kh // 2, kw // 2
    return values, structure, py, px


def numpy_dilate(mask, kernel):
    """Binary dilation using a supplied 2-D structuring element."""
    values, structure, py, px = _binary_windows(mask, kernel)
    padded = np.pad(values, ((py, py), (px, px)), mode="constant",
                    constant_values=0)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, structure.shape
    )
    return np.any(windows[..., structure], axis=-1).astype(np.uint8)


def numpy_erode(mask, kernel):
    """Binary erosion using a supplied 2-D structuring element."""
    values, structure, py, px = _binary_windows(mask, kernel)
    padded = np.pad(values, ((py, py), (px, px)), mode="constant",
                    constant_values=1)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, structure.shape
    )
    return np.all(windows[..., structure], axis=-1).astype(np.uint8)
