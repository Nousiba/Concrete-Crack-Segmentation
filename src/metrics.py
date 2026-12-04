import numpy as np


def calculate_iou(predicted_mask, ground_truth):
    predicted_mask = np.asarray(predicted_mask) > 0
    ground_truth = np.asarray(ground_truth) > 0

    intersection = np.logical_and(
        predicted_mask, ground_truth
    ).sum()

    union = np.logical_or(
        predicted_mask, ground_truth
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


def calculate_mse(original, processed):
    original = np.asarray(original, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)

    return np.mean((original - processed) ** 2)


def calculate_psnr(original, processed, max_value=255):
    mse = calculate_mse(original, processed)

    if mse == 0:
        return float("inf")

    return 10 * np.log10((max_value ** 2) / mse)
