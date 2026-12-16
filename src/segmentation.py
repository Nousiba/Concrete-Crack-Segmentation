"""Thresholding and edge-based masks that turn a grayscale image into a binary crack mask.

Work package: segmentation and thresholding.
"""

import cv2
import numpy as np
def otsu_mask(gray):
    """Threshold a grayscale image with Otsu and keep the dark side.

    Takes a 2-D grayscale image. Returns a uint8 mask of the same shape with 1
    where the pixel is darker than the Otsu threshold, which is the crack class.
    """
    _, result = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return result.astype(np.uint8)

def global_mask(gray, threshold=127):
    """Threshold a grayscale image at one fixed global value.

    Takes a 2-D grayscale image and the threshold (127 by default). Returns a
    uint8 mask of the same shape with 1 where the pixel is strictly below it.
    """
    return (gray < threshold).astype(np.uint8)

def adaptive_mask(gray, block_size=31, c=5):
    """Adaptive Gaussian thresholding that keeps the dark side.

    Takes a 2-D grayscale image, a block size and the constant C subtracted
    from the local mean. The block size is rounded up to an odd number of at
    least 3. Returns a uint8 mask of the same shape with values 0 and 1.
    """
    block_size = max(3, int(block_size) | 1)
    result = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block_size, c)
    return result.astype(np.uint8)

def combine_edges(intensity_mask, edge_mask, mode="union", distance=5):
    """Combine a threshold mask with an edge mask.

    "union" keeps every pixel of both masks. "gated" keeps an edge pixel only
    when the threshold mask has a pixel within a distance x distance window.
    "none" ignores the edge mask. Returns a uint8 0/1 mask.
    """
    if mode == "none":
        return (intensity_mask > 0).astype(np.uint8)
    if mode == "gated":
        near = cv2.dilate(intensity_mask, np.ones((distance, distance), np.uint8))
        edge_mask = np.logical_and(edge_mask, near)
    elif mode != "union":
        raise ValueError(f"Unknown edge mode: {mode}")
    return np.logical_or(intensity_mask, edge_mask).astype(np.uint8)

def gradient_masks(gray):
    """Edge and second-derivative masks for one grayscale image.

    Takes a 2-D grayscale image. Returns a dict keyed "roberts", "prewitt",
    "sobel", "laplacian" and "log". The three gradient maps are normalised and
    thresholded with Otsu; the laplacian and log maps keep the strongest 15
    percent of absolute responses. Every value is a uint8 mask with 0/1.
    """
    outputs = {}
    for name, code in [("roberts", None), ("prewitt", None), ("sobel", None)]:
        if name == "roberts":
            kx = np.array([[1, 0], [0, -1]], np.float32)
            ky = np.array([[0, 1], [-1, 0]], np.float32)
            gx = cv2.filter2D(gray, cv2.CV_32F, kx)
            gy = cv2.filter2D(gray, cv2.CV_32F, ky)
        elif name == "prewitt":
            kernel_x = np.array(
                [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32
            )
            kernel_y = np.array(
                [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32
            )
            gx = cv2.filter2D(gray, cv2.CV_32F, kernel_x)
            gy = cv2.filter2D(gray, cv2.CV_32F, kernel_y)
        else:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        scaled = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, edge = cv2.threshold(scaled, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        outputs[name] = edge.astype(np.uint8)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    log = cv2.GaussianBlur(gray, (5, 5), 1.0)
    log = cv2.Laplacian(log, cv2.CV_32F)
    outputs["laplacian"] = (np.abs(lap) > np.percentile(np.abs(lap), 85)).astype(np.uint8)
    outputs["log"] = (np.abs(log) > np.percentile(np.abs(log), 85)).astype(np.uint8)
    return outputs
