import cv2
import numpy as np


def global_threshold(img, threshold=127):
    _, result = cv2.threshold(
        img, threshold, 255, cv2.THRESH_BINARY_INV
    )
    return result


def otsu_threshold(img):
    _, result = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return result


def adaptive_threshold(img, block_size=11, c=2):
    if block_size % 2 == 0 or block_size <= 1:
        raise ValueError("block_size must be odd and greater than 1")

    return cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c
    )


def roberts_edges(img, threshold=30):
    img = img.astype(np.float32)

    kx = np.array([
        [1, 0],
        [0, -1]
    ], dtype=np.float32)

    ky = np.array([
        [0, 1],
        [-1, 0]
    ], dtype=np.float32)

    gx = cv2.filter2D(img, cv2.CV_32F, kx)
    gy = cv2.filter2D(img, cv2.CV_32F, ky)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    return (magnitude > threshold).astype(np.uint8) * 255


def prewitt_edges(img, threshold=50):
    img = img.astype(np.float32)

    kx = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    ky = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.float32)

    gx = cv2.filter2D(img, cv2.CV_32F, kx)
    gy = cv2.filter2D(img, cv2.CV_32F, ky)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    return (magnitude > threshold).astype(np.uint8) * 255


def sobel_edges(img, threshold=50):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx, gy)

    return (magnitude > threshold).astype(np.uint8) * 255


def laplacian_edges(img, threshold=30):
    lap = cv2.Laplacian(img, cv2.CV_32F)

    return (
        np.abs(lap) > threshold
    ).astype(np.uint8) * 255


def log_edges(img, threshold=30, sigma=1.0):
    blurred = cv2.GaussianBlur(
        img, (5, 5), sigma
    )

    lap = cv2.Laplacian(
        blurred, cv2.CV_32F
    )

    return (
        np.abs(lap) > threshold
    ).astype(np.uint8) * 255
