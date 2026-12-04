import numpy as np
import cv2


def negative(img):
    return 255 - img


def log_transform(img):
    img = img.astype(np.float32)
    c = 255 / np.log1p(255)
    result = c * np.log1p(img)
    return np.clip(result, 0, 255).astype(np.uint8)


def gamma_correction(img, gamma=1.0):
    img = img.astype(np.float32) / 255.0
    result = 255 * np.power(img, gamma)
    return np.clip(result, 0, 255).astype(np.uint8)


def contrast_stretch(img):
    img = img.astype(np.float32)
    minimum = img.min()
    maximum = img.max()

    if maximum == minimum:
        return img.astype(np.uint8)

    result = (img - minimum) * 255 / (maximum - minimum)
    return np.clip(result, 0, 255).astype(np.uint8)


def hist_equalize(img):
    return cv2.equalizeHist(img)


def mean_filter(img, k=3):
    return cv2.blur(img, (k, k))


def gaussian_filter(img, k=3, sigma=1.0):
    return cv2.GaussianBlur(img, (k, k), sigma)


def median_filter(img, k=3):
    return cv2.medianBlur(img, k)


def laplacian_sharpen(img):
    lap = cv2.Laplacian(img, cv2.CV_64F)
    result = img.astype(np.float64) - lap
    return np.clip(result, 0, 255).astype(np.uint8)


def sobel_sharpen(img, alpha=0.5):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx, gy)

    result = img.astype(np.float32) + alpha * magnitude
    return np.clip(result, 0, 255).astype(np.uint8)
