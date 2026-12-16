"""Reproduce the saved final-pipeline evaluation from the split manifests."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import evaluate_pipeline, summary_table


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen CSE281 pipeline on a saved split."
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Folder containing rgb/ and BW/ subfolders.",
    )
    parser.add_argument(
        "--split-csv",
        default="test_set.csv",
        help="CSV manifest with image and mask columns.",
    )
    parser.add_argument(
        "--split-name",
        choices=("development", "test"),
        default="test",
        help="Use test only for final reporting, never parameter tuning.",
    )
    parser.add_argument(
        "--config",
        default="configs/final_config.json",
        help="Frozen pipeline configuration JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments",
        help="Folder for per-image and summary CSV outputs.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    split_path = Path(args.split_csv)
    if not config_path.is_file():
        parser.error(f"Configuration file not found: {config_path}")
    if not split_path.is_file():
        parser.error(f"Split manifest not found: {split_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    pipeline_name = config.get("pipeline", "B")
    split = pd.read_csv(split_path)
    if not {"image", "mask"}.issubset(split.columns):
        parser.error("Split manifest must contain image and mask columns.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = output_dir / f"{args.split_name}_final_per_image.csv"
    summary_path = output_dir / f"{args.split_name}_final_summary.csv"

    results = evaluate_pipeline(
        args.dataset_root,
        split,
        pipeline_name,
        config=config,
        split_name=args.split_name,
        output_path=per_image_path,
    )
    summary = summary_table({pipeline_name: results})
    summary.to_csv(summary_path, index=False)

    print(f"Pipeline: {pipeline_name}")
    print(f"Split: {args.split_name} ({len(results)} images)")
    print(summary.to_string(index=False))
    print(f"Per-image results: {per_image_path}")
    print(f"Summary: {summary_path}")
    if args.split_name == "test":
        print(
            "Reminder: keep this held-out result for reporting; "
            "do not use it to change parameters."
        )


if __name__ == "__main__":
    main()
    
        
