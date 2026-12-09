
   """Edge detection, thresholding and gradient masks for crack segmentation."""
import cv2
import numpy as np

def otsu_mask(gray):
    """Threshold with Otsu and return a binary crack mask."""
    _, result = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return result.astype(np.uint8)

def global_mask(gray, threshold=127):
    """Threshold at a fixed value and return a binary mask."""
    return (gray < threshold).astype(np.uint8)

def adaptive_mask(gray, block_size=31, c=5):
    """Threshold locally with a Gaussian window and return a mask."""
    block_size = max(3, int(block_size) | 1)
    result = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block_size, c)
    return result.astype(np.uint8)

def gradient_masks(gray):
    """Return Roberts, Prewitt, Sobel, Laplacian and LoG edge masks."""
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
