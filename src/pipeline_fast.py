"""Output-identical fast path for the frozen Pipeline B configuration.

Bonus work for CSE281: the frozen pipeline calls src.segmentation.gradient_masks
and uses only its "sobel" entry, but that function builds five edge maps
(Roberts, Prewitt, Sobel, Laplacian, Laplacian-of-Gaussian), including two
percentile passes over the full image. This module runs the same stages in the
same order and computes only the Sobel map.

The prediction is bit-identical to src.pipeline.run_pipeline with the frozen
configuration; src/speed_cli.py checks that on every image of a split and
tests/test_pipeline_fast.py checks it on synthetic images.
"""
import cv2
import numpy as np

from .enhancement import contrast_stretch, median_filter
from .metrics import crack_measurement
from .segmentation import adaptive_mask


def sobel_mask(gray):
    """Sobel edge mask, exactly as the "sobel" entry of gradient_masks.

    Takes a 2-D grayscale image. Returns a uint8 mask of the same shape with
    values 0 and 1, produced by the same normalise-then-Otsu steps that
    src.segmentation.gradient_masks applies to its Sobel magnitude.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    scaled = cv2.normalize(magnitude, None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    _, edge = cv2.threshold(scaled, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return edge.astype(np.uint8)


def run_pipeline_fast(gray, config=None):
    """Run the frozen Pipeline B with the Sobel-only edge stage.

    Takes a 2-D grayscale image and the same configuration dict that
    src.pipeline.run_pipeline accepts. Returns a tuple of the uint8 prediction,
    a dict of intermediate stages and the crack measurement, matching the
    values run_pipeline returns for pipeline "B".
    """
    cfg = config or {}
    if cfg.get("edge_mode", "union") != "union" or cfg.get("component_min_area"):
        raise ValueError("the fast path supports the original Pipeline B only")
    stages = {}
    enhanced = contrast_stretch(gray)
    stages["contrast_stretch"] = enhanced

    denoised = median_filter(enhanced, int(cfg.get("smoothing_kernel", 5)))
    stages["median"] = denoised

    pred = adaptive_mask(
        denoised, int(cfg.get("adaptive_block_size", 31)),
        int(cfg.get("adaptive_C", 5))
    )
    stages["adaptive_threshold"] = pred

    edges = sobel_mask(denoised)
    pred = np.logical_or(pred, edges).astype(np.uint8)
    stages["threshold_plus_sobel"] = pred
    stages["prediction"] = pred

    return pred.astype(np.uint8), stages, crack_measurement(pred)
