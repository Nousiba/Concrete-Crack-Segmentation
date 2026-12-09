"""Point operations, histogram processing and spatial filters for enhancement."""
import cv2
import numpy as np

def negative(image):
    """Return the photographic negative, 255 minus every pixel."""
    return 255 - image

def log_transform(image):
    """Apply a logarithmic point transform that lifts dark detail."""
    x = image.astype(np.float32) / 255.0
    return np.clip(255 * np.log1p(x * 9) / np.log(10), 0, 255).astype(np.uint8)

def gamma_transform(image, gamma=0.8):
    """Apply a power-law (gamma) transform with the given exponent."""
    x = image.astype(np.float32) / 255.0
    return np.clip(255 * np.power(x, gamma), 0, 255).astype(np.uint8)

def contrast_stretch(image, low=None, high=None):
    """Stretch intensities linearly to the full 0-255 range."""
    low = float(image.min()) if low is None else low
    high = float(image.max()) if high is None else high
    if high <= low:
        return image.copy()
    return np.clip((image.astype(np.float32) - low) * 255.0 / (high - low),
                   0, 255).astype(np.uint8)

def histogram_equalization(image):
    """Equalize the histogram with OpenCV and return uint8."""
    return cv2.equalizeHist(image)

def mean_filter(image, k=3):
    """Smooth with a k by k mean filter using reflected borders."""
    return cv2.blur(image, (k, k), borderType=cv2.BORDER_REFLECT)

def gaussian_filter(image, k=3, sigma=1.0):
    """Smooth with a k by k Gaussian filter and the given sigma."""
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma,
                            borderType=cv2.BORDER_REFLECT)

def median_filter(image, k=3):
    """Smooth with a k by k median filter, which removes salt and pepper."""
    return cv2.medianBlur(image, k)

def laplacian_sharpen(image):
    """Subtract the Laplacian from the image to sharpen edges."""
    lap = cv2.Laplacian(image, cv2.CV_32F, ksize=3,
                        borderType=cv2.BORDER_REFLECT)
    return np.clip(image.astype(np.float32) - lap, 0, 255).astype(np.uint8)

def gradient_sharpen(image):
    """Add a quarter of the Sobel gradient magnitude to the image."""
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REFLECT)
    mag = cv2.magnitude(gx, gy)
    return np.clip(image.astype(np.float32) + 0.25 * mag, 0, 255).astype(np.uint8)
