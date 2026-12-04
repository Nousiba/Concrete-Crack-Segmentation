import numpy as np
import cv2


def mean_restoration(img, k=3):
    return cv2.blur(img, (k, k))


def median_restoration(img, k=3):
    return cv2.medianBlur(img, k)


def max_filter(img, k=3):
    kernel = np.ones((k, k), np.uint8)
    return cv2.dilate(img, kernel)


def min_filter(img, k=3):
    kernel = np.ones((k, k), np.uint8)
    return cv2.erode(img, kernel)


def midpoint_filter(img, k=3):
    img = img.astype(np.float32)

    maximum = cv2.dilate(img, np.ones((k, k), np.uint8))
    minimum = cv2.erode(img, np.ones((k, k), np.uint8))

    result = (maximum + minimum) / 2

    return np.clip(result, 0, 255).astype(np.uint8)


def alpha_trimmed_mean(img, k=3, d=2):
    img = img.astype(np.float32)
    padded = np.pad(img, k // 2, mode="edge")

    output = np.zeros_like(img)
    n = k * k

    if d < 0 or d >= n or d % 2 != 0:
        raise ValueError("d must be even and between 0 and k*k")

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            window = padded[i:i+k, j:j+k].flatten()
            window = np.sort(window)

            trimmed = window[d//2:n-d//2]
            output[i, j] = np.mean(trimmed)

    return np.clip(output, 0, 255).astype(np.uint8)
