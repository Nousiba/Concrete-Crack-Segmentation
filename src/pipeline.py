
   import cv2
import numpy as np
from .enhancement import contrast_stretch, gaussian_filter, median_filter, histogram_equalization
from .frequency import frequency_filter
from .segmentation import global_mask, otsu_mask, adaptive_mask, gradient_masks
from .morphology import refine
from .metrics import crack_measurement

def run_pipeline(gray, name="C", config=None):
    cfg = config or {}
    stages = {}
    enhanced = contrast_stretch(gray)
    stages["contrast_stretch"] = enhanced

    if name == "A":
        pred = otsu_mask(enhanced)
        stages["threshold_otsu"] = pred
    elif name == "B":
        denoised = median_filter(enhanced, int(cfg.get("smoothing_kernel", 5)))
        stages["median"] = denoised
        pred = adaptive_mask(denoised, int(cfg.get("adaptive_block_size", 31)),
                             int(cfg.get("adaptive_C", 5)))
        stages["adaptive_threshold"] = pred
        edges = gradient_masks(denoised)["sobel"]
        pred = np.logical_or(pred, edges).astype(np.uint8)
        stages["threshold_plus_sobel"] = pred
    elif name == "C":
        equalized = histogram_equalization(enhanced)
        stages["histogram_equalization"] = equalized
        smooth = gaussian_filter(equalized, 5, 1.0)
        stages["gaussian_smoothing"] = smooth
        freq, _, _ = frequency_filter(
            smooth, "gaussian_low", float(cfg.get("frequency_cutoff", 35)))
        stages["frequency_lowpass"] = freq
        pred = adaptive_mask(freq, int(cfg.get("adaptive_block_size", 31)),
                             int(cfg.get("adaptive_C", 5)))
        stages["adaptive_threshold"] = pred
        pred = refine(pred, int(cfg.get("morph_size", 3)),
                      cfg.get("morph_shape", "ellipse"),
                      int(cfg.get("min_object_area", 8)))
        stages["morphology"] = pred
    else:
        raise ValueError("Pipeline name must be A, B, or C")
    stages["prediction"] = pred
    return pred.astype(np.uint8), stages, crack_measurement(pred)
