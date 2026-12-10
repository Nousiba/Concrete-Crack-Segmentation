"""Time the frozen pipeline against the output-identical fast path.

Both implementations are run on the same images, the predictions are compared
pixel by pixel, and the per-image wall time of each is recorded so the speedup
can be reported with its evidence.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data import load_pair, read_split
from .pipeline import run_pipeline
from .pipeline_fast import run_pipeline_fast


def _timed(function, repeats):
    """Return the median wall time in milliseconds over repeats."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000.0)


def main():
    parser = argparse.ArgumentParser(
        description="Compare the reference and fast Pipeline B timings."
    )
    parser.add_argument("--dataset-root", required=True,
                        help="Folder containing rgb/ and BW/ subfolders.")
    parser.add_argument("--split-csv", default="test_set.csv",
                        help="CSV manifest with image and mask columns.")
    parser.add_argument("--split-name", default="test",
                        help="Label recorded in the output tables.")
    parser.add_argument("--config", default="configs/final_config.json",
                        help="Frozen pipeline configuration JSON.")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Timed runs per image and implementation.")
    parser.add_argument("--output-dir", default="experiments/bonus",
                        help="Folder for the per-image and summary CSV files.")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    pipeline_name = config.get("pipeline", "B")
    if pipeline_name != "B":
        parser.error("the fast path implements the frozen Pipeline B only")
    split = read_split(args.dataset_root, args.split_csv)

    rows = []
    for _, row in split.iterrows():
        _, gray, _ = load_pair(
            args.dataset_root, row["image"], row["mask"], 1024
        )
        reference, _, _ = run_pipeline(gray, pipeline_name, config)
        fast, _, _ = run_pipeline_fast(gray, config)
        identical = bool(np.array_equal(reference, fast))
        baseline_ms = _timed(
            lambda: run_pipeline(gray, pipeline_name, config), args.repeats
        )
        fast_ms = _timed(lambda: run_pipeline_fast(gray, config), args.repeats)
        rows.append({"image": row["image"],
                     "height": int(gray.shape[0]),
                     "width": int(gray.shape[1]),
                     "crack_pixels": int(reference.sum()),
                     "identical_predictions": identical,
                     "reference_ms": baseline_ms,
                     "fast_ms": fast_ms,
                     "speedup": baseline_ms / fast_ms})

    results = pd.DataFrame(rows)
    if not results["identical_predictions"].all():
        raise RuntimeError("the fast path changed at least one prediction")

    summary = {
        "split": args.split_name,
        "pipeline": pipeline_name,
        "smoothing_kernel": int(config.get("smoothing_kernel", 5)),
        "images": len(results),
        "repeats_per_image": args.repeats,
        "identical_predictions": int(results["identical_predictions"].sum()),
        "reference_ms_mean": float(results["reference_ms"].mean()),
        "fast_ms_mean": float(results["fast_ms"].mean()),
        "reference_ms_median": float(results["reference_ms"].median()),
        "fast_ms_median": float(results["fast_ms"].median()),
        "speedup_mean_of_per_image": float(results["speedup"].mean()),
        "speedup_median_of_per_image": float(results["speedup"].median()),
        "speedup_total": float(
            results["reference_ms"].sum() / results["fast_ms"].sum()
        ),
        "reference_seconds_total": float(results["reference_ms"].sum() / 1e3),
        "fast_seconds_total": float(results["fast_ms"].sum() / 1e3),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "processor": platform.processor() or platform.machine(),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = output_dir / f"speed_{args.split_name}_per_image.csv"
    summary_path = output_dir / f"speed_{args.split_name}_summary.csv"
    results.to_csv(per_image_path, index=False)
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"Per-image results: {per_image_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
  
