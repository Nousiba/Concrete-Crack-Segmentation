import numpy as np


def calculate_dft(img):
    img = np.asarray(img, dtype=np.float32)
    return np.fft.fft2(img)


def center_spectrum(dft):
    return np.fft.fftshift(dft)


def inverse_dft(dft):
    result = np.fft.ifft2(dft)
    return np.real(result)


def create_filter(shape, cutoff=30, filter_type="ideal",
                  mode="low", order=2):

    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2

    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt(
        (y - center_row) ** 2 +
        (x - center_col) ** 2
    )

    if cutoff <= 0:
        raise ValueError("Cutoff must be positive")

    if filter_type == "ideal":
        mask = (distance <= cutoff).astype(float)

    elif filter_type == "butterworth":
        mask = 1 / (
            1 + (distance / cutoff) ** (2 * order)
        )

    elif filter_type == "gaussian":
        mask = np.exp(
            -(distance ** 2) / (2 * cutoff ** 2)
        )

    else:
        raise ValueError("Unknown filter type")

    if mode == "high":
        mask = 1 - mask
    elif mode != "low":
        raise ValueError("Mode must be low or high")

    return mask


def apply_frequency_filter(img, cutoff=30,
                           filter_type="ideal",
                           mode="low", order=2):

    img = np.asarray(img, dtype=np.float32)

    dft = np.fft.fft2(img)
    shifted = np.fft.fftshift(dft)

    mask = create_filter(
        img.shape,
        cutoff,
        filter_type,
        mode,
        order
    )

    filtered = shifted * mask

    result = np.fft.ifft2(
        np.fft.ifftshift(filtered)
    )

    return np.clip(np.abs(result), 0, 255).astype(np.uint8)
