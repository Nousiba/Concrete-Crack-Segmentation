"""DFT spectrum and ideal, Butterworth and Gaussian frequency-domain filters."""
import cv2
import numpy as np

def centered_spectrum(image):
    """Return the centred log-magnitude spectrum of an image."""
    f = np.fft.fftshift(np.fft.fft2(image.astype(np.float32)))
    return 20 * np.log(np.abs(f) + 1)

def frequency_filter(image, kind="gaussian_low", cutoff=35, order=2):
    """Filter in the frequency domain and return image, spectrum and mask."""
    rows, cols = image.shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    distance = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
    d0 = max(float(cutoff), 1.0)
    if kind == "ideal_low":
        mask = (distance <= d0).astype(np.float32)
    elif kind == "ideal_high":
        mask = (distance > d0).astype(np.float32)
    elif kind == "gaussian_low":
        mask = np.exp(-(distance ** 2) / (2 * d0 ** 2))
    elif kind == "gaussian_high":
        mask = 1 - np.exp(-(distance ** 2) / (2 * d0 ** 2))
    elif kind == "butterworth_low":
        mask = 1 / (1 + (distance / d0) ** (2 * order))
    elif kind == "butterworth_high":
        mask = 1 / (1 + (d0 / np.maximum(distance, 1e-6)) ** (2 * order))
    else:
        raise ValueError(f"Unknown frequency filter: {kind}")
    spectrum = np.fft.fftshift(np.fft.fft2(image.astype(np.float32)))
    restored = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    return np.clip(restored, 0, 255).astype(np.uint8), centered_spectrum(image), mask
