"""Three progressively more sophisticated crack segmentation pipelines."""
import numpy as np
from .enhancement import (
    contrast_stretch, gaussian_filter, median_filter, histogram_equalization
)
from .frequency import frequency_filter
from .segmentation import (
    otsu_mask, adaptive_mask, combine_edges, gradient_masks
)
from .morphology import refine, remove_small
from .metrics import crack_measurement


def run_pipeline(gray, name="C", config=None):
    """Run one of the three classical segmentation pipelines.

    Pipeline C exposes each stage as a config flag so the development ablations
    can be reproduced exactly without maintaining separate, hidden code paths.
    """
    cfg = config or {}
    stages = {}
    enhanced = contrast_stretch(gray)
    stages["contrast_stretch"] = enhanced

    if name == "A":
        pred = otsu_mask(enhanced)
        stages["threshold_otsu"] = pred
    elif name == "B":
        denoised = median_filter(
            enhanced, int(cfg.get("smoothing_kernel", 5))
        )
        stages["median"] = denoised
        pred = adaptive_mask(
            denoised, int(cfg.get("adaptive_block_size", 31)),
            int(cfg.get("adaptive_C", 5))
        )
        stages["adaptive_threshold"] = pred
        edges = gradient_masks(denoised)["sobel"]
        pred = combine_edges(pred, edges, cfg.get("edge_mode", "union"))
        stages["threshold_plus_sobel"] = pred
        if cfg.get("component_min_area", 0):
            pred = remove_small(pred, int(cfg["component_min_area"]))
            stages["component_filter"] = pred
    elif name == "C":
        work = enhanced
        if cfg.get("use_equalization", True):
            work = histogram_equalization(work)
            stages["histogram_equalization"] = work
        if cfg.get("use_smoothing", True):
            work = gaussian_filter(
                work, int(cfg.get("smoothing_kernel", 5)),
                float(cfg.get("smoothing_sigma", 1.0))
            )
            stages["gaussian_smoothing"] = work
        if cfg.get("use_frequency", True):
            work, _, _ = frequency_filter(
                work, cfg.get("frequency_kind", "gaussian_low"),
                float(cfg.get("frequency_cutoff", 35))
            )
            stages["frequency_filter"] = work
        pred = adaptive_mask(
            work, int(cfg.get("adaptive_block_size", 31)),
            int(cfg.get("adaptive_C", 5))
        )
        stages["adaptive_threshold"] = pred
        if cfg.get("use_morphology", True):
            pred = refine(
                pred, int(cfg.get("morph_size", 3)),
                cfg.get("morph_shape", "ellipse"),
                int(cfg.get("min_object_area", 8))
            )
            stages["morphology"] = pred
    else:
        raise ValueError("Pipeline name must be A, B, or C")

    stages["prediction"] = pred
    return pred.astype(np.uint8), stages, crack_measurement(pred)
