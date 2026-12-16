"""Frequency-domain filtering of grayscale images using FFT masks.

Work package: restoration and frequency-domain processing.
"""

import numpy as np

def centered_spectrum(image):
    """Centered log magnitude spectrum of a grayscale image.

    Takes a 2-D grayscale image. Returns a float array of the same shape
    holding 20*log(|FFT| + 1) after fftshift, for display only.
    """
    f = np.fft.fftshift(np.fft.fft2(image.astype(np.float32)))
    return 20 * np.log(np.abs(f) + 1)

def frequency_filter(image, kind="gaussian_low", cutoff=35, order=2):
    """Filter a grayscale image in the frequency domain.

    Takes a 2-D grayscale image, a filter name ("ideal_low", "ideal_high",
    "gaussian_low", "gaussian_high", "butterworth_low" or
    "butterworth_high"), a cutoff radius in pixels and a Butterworth order.
    Returns a tuple of three values: the filtered uint8 image clipped to
    0-255, the centered spectrum of the input, and the float32 mask that was
    applied. Raises ValueError for an unknown filter name.
    """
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
    display = 20 * np.log(np.abs(spectrum) + 1)
    return np.clip(restored, 0, 255).astype(np.uint8), display, mask
