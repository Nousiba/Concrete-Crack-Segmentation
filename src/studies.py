"""Development-only method comparisons required by section 3.4 of the brief.

Every study takes a list of (name, gray, truth) samples that are already
loaded, runs each method on all of them and returns one row per image and
method. src/study_cli.py loads the development split, saves the tables and
figures, and writes the experiment log. Nothing here reads the test split.
"""
import time

import cv2
import numpy as np

from . import enhancement as en
from .data import degrade
from .frequency import frequency_filter
from .metrics import iou_score, mse, precision_recall, psnr
from .morphology import (
    open_close, refine, remove_small, structuring_element
)
from .pipeline import run_pipeline
from .restoration import restore
from .segmentation import adaptive_mask, global_mask, gradient_masks, otsu_mask

NOISES = ("gaussian", "salt_pepper", "speckle", "poisson")
LEVELS = (10, 20, 30)
SEEDS = (11, 22, 33)
BEST_C = {"use_equalization": False}

ENHANCERS = {
    "none": lambda g: g,
    "negative": en.negative,
    "log": en.log_transform,
    "gamma_0.5": lambda g: en.gamma_transform(g, 0.5),
    "gamma_1.5": lambda g: en.gamma_transform(g, 1.5),
    "contrast_stretch": en.contrast_stretch,
    "histogram_equalization": en.histogram_equalization,
    "mean_5": lambda g: en.mean_filter(g, 5),
    "gaussian_5": lambda g: en.gaussian_filter(g, 5, 1.0),
    "median_5": lambda g: en.median_filter(g, 5),
    "laplacian_sharpen": en.laplacian_sharpen,
    "gradient_sharpen": en.gradient_sharpen,
}

RESTORERS = ("mean", "gaussian", "median", "max", "min", "midpoint",
             "alpha_trimmed")

CANDIDATES = [
    ("A", {}),
    ("B", {"smoothing_kernel": 3}),
    ("B", {"smoothing_kernel": 5}),
    ("B", {"smoothing_kernel": 7}),
    ("B", {"smoothing_kernel": 9}),
    ("B", {"smoothing_kernel": 7, "edge_mode": "gated"}),
    ("B", {"smoothing_kernel": 7, "edge_mode": "none"}),
    ("B", {"smoothing_kernel": 7, "adaptive_C": 10}),
    ("B", {"smoothing_kernel": 7, "component_min_area": 200}),
    ("C", {}),
    ("C", {"frequency_cutoff": 20}),
    ("C", {"frequency_cutoff": 50}),
    ("C", {"use_smoothing": False}),
    ("C", {"use_frequency": False}),
    ("C", {"use_morphology": False}),
    ("C", {**BEST_C}),
    ("C", {**BEST_C, "frequency_cutoff": 20}),
    ("C", {**BEST_C, "frequency_cutoff": 50}),
    ("C", {**BEST_C, "morph_size": 7, "morph_shape": "rect"}),
    ("C", {**BEST_C, "min_object_area": 200}),
]


def _score(name, truth, pred, seconds, **labels):
    """One result row for a predicted mask."""
    precision, recall = precision_recall(truth, pred)
    return {"image": name, **labels, "IoU": iou_score(truth, pred),
            "precision": precision, "recall": recall, "time_s": seconds}


def enhancement_study(samples):
    """Every enhancement before a global and before an adaptive threshold.

    The negative reverses the intensity order, so its mask is taken on the
    bright side: g < 127 is the same set of pixels as 255 - g > 128.
    """
    rows = []
    for name, gray, truth in samples:
        for method, function in ENHANCERS.items():
            start = time.perf_counter()
            image = function(gray)
            seconds = time.perf_counter() - start
            if method == "negative":
                image = 255 - image
            for segmenter, mask in (("global_127", global_mask(image)),
                                    ("adaptive", adaptive_mask(image))):
                rows.append(_score(name, truth, mask, seconds,
                                   method=method, segmenter=segmenter))
    return rows


def restoration_study(samples, levels=LEVELS, seeds=SEEDS):
    """MSE and PSNR of every filter under four noise models."""
    rows = []
    for name, gray, _ in samples:
        for noise in NOISES:
            for level in levels:
                for seed in seeds:
                    noisy = degrade(gray, noise, level, seed)
                    for method in ("unprocessed",) + RESTORERS:
                        start = time.perf_counter()
                        output = (noisy if method == "unprocessed"
                                  else restore(noisy, method, 3))
                        rows.append({
                            "image": name, "noise": noise, "level": level,
                            "seed": seed, "method": method,
                            "MSE": mse(gray, output),
                            "PSNR": psnr(gray, output),
                            "time_s": time.perf_counter() - start})
    return rows


def equivalent_gaussian(gray, cutoff):
    """Spatial Gaussian matching the Gaussian low-pass of radius cutoff.

    exp(-u^2 / 2 D0^2) on an axis of N samples is the transform of a Gaussian
    with sigma = N / (2 pi D0), so the two axes get different sigmas when the
    image is not square. Borders are reflected; the DFT wraps around instead.
    """
    rows, cols = gray.shape
    return cv2.GaussianBlur(
        gray, (0, 0), sigmaX=cols / (2 * np.pi * cutoff),
        sigmaY=rows / (2 * np.pi * cutoff), borderType=cv2.BORDER_REFLECT)


def frequency_study(samples, cutoffs=(20, 35, 50)):
    """Low-pass families and the equivalent spatial filter at each D0.

    Each output feeds the same adaptive threshold. The PSNR column compares
    the filtered image with the filter input, so it measures how much the
    filter changed the image, not restoration quality.
    """
    rows = []
    for name, gray, truth in samples:
        base = en.contrast_stretch(gray)
        for cutoff in cutoffs:
            for method in ("ideal_low", "butterworth_low", "gaussian_low",
                           "spatial_gaussian"):
                start = time.perf_counter()
                if method == "spatial_gaussian":
                    image = equivalent_gaussian(base, cutoff)
                else:
                    image, _, _ = frequency_filter(base, method, cutoff)
                seconds = time.perf_counter() - start
                rows.append({**_score(name, truth, adaptive_mask(image),
                                      seconds, method=method, cutoff=cutoff),
                             "PSNR": psnr(base, image)})
    return rows


def detector_study(samples):
    """Five edge detectors and three thresholds on the same smoothed input."""
    rows = []
    for name, gray, truth in samples:
        image = en.median_filter(en.contrast_stretch(gray), 7)
        start = time.perf_counter()
        masks = gradient_masks(image)
        seconds = (time.perf_counter() - start) / len(masks)
        for method, mask in masks.items():
            rows.append(_score(name, truth, mask, seconds, method=method))
        for method, function in (("global_127", global_mask),
                                 ("otsu", otsu_mask),
                                 ("adaptive", adaptive_mask)):
            start = time.perf_counter()
            mask = function(image)
            rows.append(_score(name, truth, mask,
                               time.perf_counter() - start, method=method))
    return rows


def morphology_study(samples):
    """Order, size, shape and clean-up steps on the Pipeline C raw mask."""
    raw_config = {**BEST_C, "use_morphology": False}
    rows = []
    for name, gray, truth in samples:
        raw, _, _ = run_pipeline(gray, "C", raw_config)
        variants = {"none": lambda m: m,
                    "remove_small_only_8": lambda m: remove_small(m, 8),
                    "remove_small_only_200": lambda m: remove_small(m, 200)}
        for size in (3, 5, 7):
            for shape in ("ellipse", "rect"):
                for order in ("open_close", "close_open"):
                    variants[f"{order}_{size}_{shape}"] = (
                        lambda m, k=size, s=shape, o=order:
                        open_close(m, k, s, o))
                variants[f"full_refine_{size}_{shape}"] = (
                    lambda m, k=size, s=shape: refine(m, k, s, 8))
        for method, function in variants.items():
            start = time.perf_counter()
            mask = function(raw)
            rows.append(_score(name, truth, mask,
                               time.perf_counter() - start, method=method))
    return rows


def resolution_study(samples):
    """Spatial-resolution and gray-level reduction scored with IoU.

    Two references are scored: the fixed threshold baseline and Pipeline C
    without equalization, so the answer does not rest on one method.
    """
    rows = []
    for name, gray, truth in samples:
        height, width = gray.shape
        versions = {}
        for scale in (1.0, 0.5, 0.25, 0.125):
            small = cv2.resize(gray, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
            versions[f"scale_{scale}"] = cv2.resize(
                small, (width, height), interpolation=cv2.INTER_NEAREST)
        for levels in (64, 16, 8, 4):
            step = 256 // levels
            versions[f"levels_{levels}"] = (
                (gray // step) * (255.0 / (levels - 1))).astype(np.uint8)
        for setting, image in versions.items():
            rows.append(_score(name, truth, global_mask(image), 0.0,
                               method=setting, segmenter="global_127"))
            pred, _, _ = run_pipeline(image, "C", BEST_C)
            rows.append(_score(name, truth, pred, 0.0, method=setting,
                               segmenter="pipeline_C_no_equalization"))
    return rows


def describe(config):
    """Compact text form of a configuration, used as a method name."""
    return "; ".join(f"{k}={v}" for k, v in config.items()) or "default"


def ranking_study(samples):
    """Both baselines and every listed configuration, ranked together."""
    kernel = structuring_element(3, "ellipse")
    rows = []
    for name, gray, truth in samples:
        start = time.perf_counter()
        mask = global_mask(gray)
        rows.append(_score(name, truth, mask, time.perf_counter() - start,
                           method="baseline | fixed threshold 127"))
        start = time.perf_counter()
        mask = cv2.morphologyEx(otsu_mask(gray), cv2.MORPH_OPEN, kernel)
        rows.append(_score(name, truth, mask, time.perf_counter() - start,
                           method="baseline | Otsu + 3x3 opening"))
        for pipeline, config in CANDIDATES:
            start = time.perf_counter()
            pred, _, _ = run_pipeline(gray, pipeline, config)
            rows.append(_score(name, truth, pred,
                               time.perf_counter() - start,
                               method=f"{pipeline} | {describe(config)}"))
    return rows


def noise_study(samples, pipeline, config, levels=LEVELS, seeds=SEEDS):
    """Segmentation IoU of one frozen pipeline on degraded inputs."""
    rows = []
    for name, gray, truth in samples:
        for noise in ("gaussian", "salt_pepper"):
            for level in levels:
                for seed in seeds:
                    noisy = degrade(gray, noise, level, seed)
                    start = time.perf_counter()
                    pred, _, _ = run_pipeline(noisy, pipeline, config)
                    rows.append(_score(
                        name, truth, pred, time.perf_counter() - start,
                        pipeline=pipeline, noise=noise, level=level,
                        seed=seed))
    return rows
