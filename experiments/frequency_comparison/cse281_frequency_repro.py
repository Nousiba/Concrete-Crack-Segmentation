#!/usr/bin/env python3
"""Reproduce the CSE281 development-set frequency/spatial comparison.

This reads the v1.0 repository's development_set.csv and the image-column JPEGs
from a local folder. It does not download images or write into the repository.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CUTOFFS = (15, 35, 60)
FREQ_KINDS = ("ideal_low", "butterworth_low", "gaussian_low")
SPATIAL_METHODS = ("mean", "gaussian", "median")
BUTTERWORTH_ORDER = 2
SPATIAL_K = 3
TIMING_SCOPE = (
    "Frequency: mask/IFFT/clip per configuration plus 1/9 share of image FFT "
    "and distance-map setup; unused display-only centered_spectrum omitted. "
    "Spatial: direct restore() call."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True,
                   help="Local checkout of the repository at tag v1.0")
    p.add_argument("--images-dir", type=Path, required=True,
                   help="Folder containing the selected development JPEGs only")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Output folder, outside the repository")
    p.add_argument("--visual-image", default="093.jpg",
                   help="Development image for the before/after spectrum figure")
    p.add_argument("--limit-images", type=int, default=None,
                   help="Optional smoke-test limit; omit to process all 311 images")
    p.add_argument("--visual-only", action="store_true",
                   help="Only write the before/after spectrum figure; do not run the comparison")
    return p.parse_args()


def load_split(repo: Path, images_dir: Path, limit: int | None):
    split_path = repo / "development_set.csv"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing split CSV: {split_path}")
    with split_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if "image" not in (rows[0].keys() if rows else []):
        raise ValueError("development_set.csv has no image column")
    names = [r["image"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image names in development_set.csv")
    all_dev_names = {name.casefold() for name in names}
    if limit is None and len(names) != 311:
        raise ValueError(f"Expected 311 development images at v1.0, found {len(names)}")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit-images must be positive")
        rows = rows[:limit]
    paths = [p for p in images_dir.iterdir() if p.is_file()]
    lookup = {}
    for path in paths:
        key = path.name.casefold()
        if key in lookup:
            raise ValueError("Duplicate image filenames after case-folding")
        lookup[key] = path
    selected = []
    missing = []
    for row in rows:
        path = lookup.get(row["image"].casefold())
        if path is None:
            missing.append(row["image"])
        else:
            selected.append((row["image"], path))
    if missing:
        raise FileNotFoundError(f"{len(missing)} development images are missing; first: {missing[0]}")
    return rows, selected, lookup, all_dev_names


def lowpass_mask(distance: np.ndarray, kind: str, cutoff: int) -> np.ndarray:
    # Same mask definitions and cutoff floor as src/frequency.py.
    d0 = max(float(cutoff), 1.0)
    if kind == "ideal_low":
        return (distance <= d0).astype(np.float32)
    if kind == "gaussian_low":
        return np.exp(-(distance ** 2) / (2 * d0 ** 2))
    if kind == "butterworth_low":
        return 1 / (1 + (distance / d0) ** (2 * BUTTERWORTH_ORDER))
    raise ValueError(kind)


def cached_frequency_output(spectrum: np.ndarray, distance: np.ndarray,
                            kind: str, cutoff: int) -> np.ndarray:
    mask = lowpass_mask(distance, kind, cutoff)
    restored = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    return np.clip(restored, 0, 255).astype(np.uint8)


def mse_psnr(output: np.ndarray, original: np.ndarray) -> tuple[float, float]:
    delta = np.subtract(output, original, dtype=np.int16).astype(np.int32)
    mse = float(np.mean(delta * delta, dtype=np.float64))
    psnr = float("inf") if mse == 0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return mse, psnr


def run_comparison(repo: Path, selected: list[tuple[str, Path]], output_dir: Path):
    sys.path.insert(0, str(repo / "src"))
    from restoration import restore

    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = output_dir / "cse281_frequency_comparison_per_image.csv"
    rows_out = []
    n_freq = len(FREQ_KINDS) * len(CUTOFFS)

    for index, (name, path) in enumerate(selected, 1):
        original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if original is None or original.ndim != 2:
            raise ValueError(f"Could not decode grayscale image: {path.name}")
        h, w = original.shape
        t0 = time.perf_counter()
        spectrum = np.fft.fftshift(np.fft.fft2(original.astype(np.float32)))
        fft_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        u = np.arange(h) - h // 2
        v = np.arange(w) - w // 2
        distance = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
        distance_seconds = time.perf_counter() - t0
        common_share_ms = (fft_seconds + distance_seconds) * 1000.0 / n_freq

        for kind in FREQ_KINDS:
            for cutoff in CUTOFFS:
                t0 = time.perf_counter()
                output = cached_frequency_output(spectrum, distance, kind, cutoff)
                elapsed = time.perf_counter() - t0
                mse, psnr = mse_psnr(output, original)
                rows_out.append([
                    name, kind, cutoff, BUTTERWORTH_ORDER, "", "", h * w,
                    f"{mse:.9f}", f"{psnr:.9f}",
                    f"{elapsed * 1000.0 + common_share_ms:.6f}", TIMING_SCOPE,
                ])
                del output

        for method in SPATIAL_METHODS:
            t0 = time.perf_counter()
            output = restore(original, method=method, k=SPATIAL_K)
            elapsed = time.perf_counter() - t0
            mse, psnr = mse_psnr(output, original)
            sigma = 1 if method == "gaussian" else ""
            rows_out.append([
                name, method, "", "", SPATIAL_K, sigma, h * w,
                f"{mse:.9f}", f"{psnr:.9f}", f"{elapsed * 1000.0:.6f}",
                TIMING_SCOPE,
            ])
            del output
        if index % 10 == 0 or index == len(selected):
            print(f"processed {index}/{len(selected)} images", flush=True)

    with per_image_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "image", "filter", "d0_px", "butterworth_order", "kernel_size",
            "gaussian_sigma_x", "pixels", "mse", "psnr_db",
            "processing_ms_per_image", "timing_scope",
        ])
        w.writerows(rows_out)

    grouped = defaultdict(lambda: {"mse": [], "psnr": [], "time": [], "images": set(), "pixels": []})
    for row in rows_out:
        image, kind, cutoff, order, kernel, sigma, pixels, mse, psnr, ms, _ = row
        key = (kind, str(cutoff), str(order), str(kernel), str(sigma))
        bucket = grouped[key]
        bucket["mse"].append(float(mse))
        bucket["psnr"].append(float(psnr))
        bucket["time"].append(float(ms))
        bucket["images"].add(image)
        bucket["pixels"].append(int(pixels))

    summary_path = output_dir / "cse281_frequency_comparison_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "filter", "d0_px", "butterworth_order", "kernel_size",
            "gaussian_sigma_x", "image_count", "mean_per_image_mse",
            "mean_per_image_psnr_db", "std_per_image_psnr_db",
            "mean_processing_ms_per_image", "median_processing_ms_per_image",
            "mean_pixels", "timing_scope",
        ])
        for key, vals in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
            w.writerow([
                *key, len(vals["images"]), f"{np.mean(vals['mse']):.9f}",
                f"{np.mean(vals['psnr']):.9f}", f"{np.std(vals['psnr']):.9f}",
                f"{np.mean(vals['time']):.6f}", f"{np.median(vals['time']):.6f}",
                f"{np.mean(vals['pixels']):.1f}", TIMING_SCOPE,
            ])
    return per_image_path, summary_path


def fit_panel(image: np.ndarray, label: str, width: int = 640, height: int = 480) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    canvas = np.zeros((height + 46, width, 3), dtype=np.uint8)
    x = (width - nw) // 2
    y = 46 + (height - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    cv2.rectangle(canvas, (0, 0), (width, 45), (18, 18, 18), -1)
    cv2.putText(canvas, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def spectrum_panel(spectrum: np.ndarray, label: str, vmax: float,
                   width: int = 640, height: int = 480) -> np.ndarray:
    display = np.clip(spectrum, 0.0, vmax) / max(vmax, 1e-12)
    display = np.uint8(np.clip(display * 255.0, 0, 255))
    color = cv2.applyColorMap(display, cv2.COLORMAP_TURBO)
    return fit_panel(color, label, width, height)


def write_spectrum_visual(repo: Path, name: str, image_path: Path, output_dir: Path):
    sys.path.insert(0, str(repo / "src"))
    from frequency import frequency_filter
    original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise ValueError(f"Could not decode visual image: {image_path.name}")
    filtered, _, mask = frequency_filter(original, kind="gaussian_low", cutoff=60,
                                         order=BUTTERWORTH_ORDER)
    spectrum = np.fft.fftshift(np.fft.fft2(original.astype(np.float32)))
    before = 20 * np.log(np.abs(spectrum) + 1)
    after = 20 * np.log(np.abs(spectrum * mask) + 1)
    vmax = float(np.percentile(before, 99.7))
    panels = [
        fit_panel(original, f"Original: {name}"),
        fit_panel(filtered, "Gaussian low-pass output, D0=60 px"),
        spectrum_panel(before, "Before: input log-spectrum, shared scale", vmax),
        spectrum_panel(after, "After Gaussian mask, pre-inverse, same scale", vmax),
    ]
    canvas = cv2.vconcat([cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])])
    path = output_dir / "cse281_spectrum_before_after.png"
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError("Could not write the spectrum visual")
    return path


def main():
    args = parse_args()
    repo = args.repo.resolve()
    images_dir = args.images_dir.resolve()
    output_dir = args.output_dir.resolve()
    rows, selected, lookup, all_dev_names = load_split(repo, images_dir, args.limit_images)
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_name = args.visual_image
    if visual_name.casefold() not in all_dev_names:
        raise ValueError(f"Visual image is not in the development split: {visual_name}")
    visual_input = lookup.get(visual_name.casefold())
    if visual_input is None:
        raise FileNotFoundError(f"Missing visual development image: {visual_name}")
    if args.visual_only:
        visual_path = write_spectrum_visual(repo, visual_name, visual_input, output_dir)
        print(f"Wrote {visual_path}")
        return
    per_image_path, summary_path = run_comparison(repo, selected, output_dir)
    visual_path = write_spectrum_visual(repo, visual_name, visual_input, output_dir)
    print(f"Wrote {per_image_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {visual_path}")


if __name__ == "__main__":
    main()
