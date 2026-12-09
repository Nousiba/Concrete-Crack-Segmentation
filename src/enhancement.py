import cv2
import numpy as np

def negative(image):
    return 255 - image

def log_transform(image):
    x = image.astype(np.float32) / 255.0
    return np.clip(255 * np.log1p(x * 9) / np.log(10), 0, 255).astype(np.uint8)

def gamma_transform(image, gamma=0.8):
    x = image.astype(np.float32) / 255.0
    return np.clip(255 * np.power(x, gamma), 0, 255).astype(np.uint8)

def contrast_stretch(image, low=None, high=None):
    low = float(image.min()) if low is None else low
    high = float(image.max()) if high is None else high
    if high <= low:
        return image.copy()
    return np.clip((image.astype(np.float32) - low) * 255.0 / (high - low),
                   0, 255).astype(np.uint8)

def histogram_equalization(image):
    return cv2.equalizeHist(image)

def mean_filter(image, k=3):
    return cv2.blur(image, (k, k), borderType=cv2.BORDER_REFLECT)

def gaussian_filter(image, k=3, sigma=1.0):
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma,
                            borderType=cv2.BORDER_REFLECT)

def median_filter(image, k=3):
    return cv2.medianBlur(image, k)

def laplacian_sharpen(image):
    lap = cv2.Laplacian(image, cv2.CV_32F, ksize=3,
                        borderType=cv2.BORDER_REFLECT)
    return np.clip(image.astype(np.float32) - lap, 0, 255).astype(np.uint8)

def gradient_sharpen(image):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REFLECT)
    mag = cv2.magnitude(gx, gy)
    return np.clip(image.astype(np.float32) + 0.25 * mag, 0, 255).astype(np.uint8)
