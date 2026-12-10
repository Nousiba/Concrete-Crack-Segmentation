"""Reproduce controlled-noise and restoration experiments on development data.

Run from the repository root. The script never reads the held-out test split.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import (
    evaluate_noise_robustness,
    restoration_experiment,
    summarize_noise_robustness,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run reproducible restoration and noise-robustness studies."
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument(
        "--split-csv", default="development_set.csv",
        help="Development manifest only; test_set.csv is intentionally rejected.",
    )
    parser.add_argument(
        "--config", default="configs/final_config.json",
        help="Frozen configuration selected using development data.",
    )
    parser.add_argument("--output-dir", default="experiments")
    parser.add_argument("--levels", nargs="+", type=int, default=[10, 20, 30])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument(
        "--skip-restoration", action="store_true",
        help="Skip the separate restoration-filter comparison.",
    )
    parser.add_argument(
        "--skip-noise", action="store_true",
        help="Skip final-pipeline segmentation robustness under noise.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    split_path = Path(args.split_csv)
    if split_path.name.lower() != "development_set.csv":
        raise ValueError(
            "Controlled-noise experiments must use development_set.csv only."
        )
    if len(args.levels) != 3 or len(args.seeds) != 3:
        raise ValueError("Provide exactly three noise levels and three seeds.")
    if any(level <= 0 for level in args.levels):
        raise ValueError("Noise levels must be positive.")
    if len(set(args.seeds)) != 3:
        raise ValueError("The three random seeds must be distinct.")

    split = pd.read_csv(split_path)
    required = {"image", "mask"}
    if not required.issubset(split.columns):
        raise ValueError(f"{split_path} must contain image and mask columns.")

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    pipeline = config["pipeline"]
    pipeline_config = {
        key: value for key, value in config.items()
        if key not in {
            "pipeline", "development_mean_IoU", "selection_source",
            "development_images", "test_images", "test_mean_IoU",
            "test_std_IoU", "test_mean_precision", "test_mean_recall",
            "test_mean_time_seconds", "test_evaluation_status",
        }
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_noise and args.skip_restoration:
        raise ValueError("At least one experiment family must be enabled.")

    if not args.skip_noise:
        robustness = evaluate_noise_robustness(
            args.dataset_root,
            split,
            pipeline,
            pipeline_config,
            levels=tuple(args.levels),
            seeds=tuple(args.seeds),
        )
        robustness.to_csv(
            output_dir / "final_pipeline_noise_robustness_per_run.csv",
            index=False,
        )
        summary = summarize_noise_robustness(robustness)
        summary.to_csv(
            output_dir / "final_pipeline_noise_robustness_summary.csv",
            index=False,
        )

    if not args.skip_restoration:
        restoration = restoration_experiment(args.dataset_root, split)
        restoration.to_csv(
            output_dir / "restoration_filter_comparison_per_run.csv",
            index=False,
        )
        restoration_summary = (
            restoration.groupby(["noise", "level", "filter"])[
                ["MSE", "PSNR", "time_s"]
            ].agg(["mean", "std"]).reset_index()
        )
        restoration_summary.to_csv(
            output_dir / "restoration_filter_comparison_summary.csv",
            index=False,
        )

    print(f"Development images: {len(split)}")
    print(f"Frozen pipeline: {pipeline}")
    if not args.skip_noise:
        print(f"Noise levels: {args.levels}; seeds: {args.seeds}")
    print(f"Saved experiment outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
       
           

   
