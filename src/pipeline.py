import cv2

from .enhancement import contrast_stretch
from .restoration import median_restoration
from .segmentation import (
    global_threshold,
    otsu_threshold,
    adaptive_threshold
)
from .morphology import (
    closing,
    fill_holes,
    remove_small_objects
)


def prepare_image(image):
    if image.ndim == 3:
        image = cv2.cvtColor(
            image, cv2.COLOR_RGB2GRAY
        )

    return image


# Pipeline A: Basic Segmentation
def pipeline_a(image):
    gray = prepare_image(image)

    enhanced = contrast_stretch(gray)

    mask = otsu_threshold(enhanced)

    return mask


# Pipeline B: Noise Removal + Adaptive Segmentation
def pipeline_b(image):
    gray = prepare_image(image)

    enhanced = contrast_stretch(gray)

    denoised = median_restoration(
        enhanced, k=3
    )

    mask = adaptive_threshold(
        denoised, block_size=11, c=2
    )

    return mask


# Pipeline C: Segmentation + Morphology
def pipeline_c(image):
    gray = prepare_image(image)

    enhanced = contrast_stretch(gray)

    denoised = median_restoration(
        enhanced, k=3
    )

    mask = adaptive_threshold(
        denoised, block_size=11, c=2
    )

    cleaned = closing(
        mask, size=3, shape="rect"
    )

    filled = fill_holes(cleaned)

    final_mask = remove_small_objects(
        filled, min_size=20
    )

    return final_mask


def run_pipeline(image, pipeline_name="A"):

    pipelines = {
        "A": pipeline_a,
        "B": pipeline_b,
        "C": pipeline_c
    }

    if pipeline_name not in pipelines:
        raise ValueError(
            "Pipeline must be A, B, or C"
        )

    return pipelines[pipeline_name](image)
