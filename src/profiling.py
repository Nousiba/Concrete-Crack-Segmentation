"""Stage-level profiling for the three classical segmentation pipelines."""
import time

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


def profile_pipeline(gray, name="B", config=None):
    """Run a pipeline and return its prediction, stages, metrics and stage times.

    The operation order and parameters mirror src.pipeline.run_pipeline.
    Timings are measured per call and are diagnostic, not benchmark guarantees.
    """
    cfg = config or {}
    stages = {}
    timings = {}

    start = time.perf_counter()
    enhanced = contrast_stretch(gray)
    timings["contrast_stretch"] = time.perf_counter() - start
    stages["contrast_stretch"] = enhanced

    if name == "A":
        start = time.perf_counter()
        pred = otsu_mask(enhanced)
        timings["otsu_threshold"] = time.perf_counter() - start
        stages["threshold_otsu"] = pred
    elif name == "B":
        start = time.perf_counter()
        denoised = median_filter(
            enhanced, int(cfg.get("smoothing_kernel", 5))
        )
        timings["median_filter"] = time.perf_counter() - start
        stages["median"] = denoised

        start = time.perf_counter()
        pred = adaptive_mask(
            denoised, int(cfg.get("adaptive_block_size", 31)),
            int(cfg.get("adaptive_C", 5))
        )
        timings["adaptive_threshold"] = time.perf_counter() - start
        stages["adaptive_threshold"] = pred

        start = time.perf_counter()
        edges = gradient_masks(denoised)["sobel"]
        timings["gradient_masks"] = time.perf_counter() - start

        start = time.perf_counter()
        pred = combine_edges(pred, edges, cfg.get("edge_mode", "union"))
        timings["edge_union"] = time.perf_counter() - start
        stages["threshold_plus_sobel"] = pred
        if cfg.get("component_min_area", 0):
            start = time.perf_counter()
            pred = remove_small(pred, int(cfg["component_min_area"]))
            timings["component_filter"] = time.perf_counter() - start
            stages["component_filter"] = pred
    elif name == "C":
        work = enhanced
        if cfg.get("use_equalization", True):
            start = time.perf_counter()
            work = histogram_equalization(work)
            timings["histogram_equalization"] = time.perf_counter() - start
            stages["histogram_equalization"] = work
        if cfg.get("use_smoothing", True):
            start = time.perf_counter()
            work = gaussian_filter(
                work, int(cfg.get("smoothing_kernel", 5)),
                float(cfg.get("smoothing_sigma", 1.0))
            )
            timings["gaussian_smoothing"] = time.perf_counter() - start
            stages["gaussian_smoothing"] = work
        if cfg.get("use_frequency", True):
            start = time.perf_counter()
            work, _, _ = frequency_filter(
                work, cfg.get("frequency_kind", "gaussian_low"),
                float(cfg.get("frequency_cutoff", 35))
            )
            timings["frequency_filter"] = time.perf_counter() - start
            stages["frequency_filter"] = work

        start = time.perf_counter()
        pred = adaptive_mask(
            work, int(cfg.get("adaptive_block_size", 31)),
            int(cfg.get("adaptive_C", 5))
        )
        timings["adaptive_threshold"] = time.perf_counter() - start
        stages["adaptive_threshold"] = pred

        if cfg.get("use_morphology", True):
            start = time.perf_counter()
            pred = refine(
                pred, int(cfg.get("morph_size", 3)),
                cfg.get("morph_shape", "ellipse"),
                int(cfg.get("min_object_area", 8))
            )
            timings["morphology"] = time.perf_counter() - start
            stages["morphology"] = pred
    else:
        raise ValueError("Pipeline name must be A, B, or C")

    stages["prediction"] = pred
    start = time.perf_counter()
    measurement = crack_measurement(pred)
    timings["measurement"] = time.perf_counter() - start
    timings["total_stages"] = sum(timings.values())
    return pred.astype(np.uint8), stages, measurement, timings
