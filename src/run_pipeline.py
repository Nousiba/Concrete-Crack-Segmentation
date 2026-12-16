"""Run a selected classical crack-segmentation pipeline on one image."""
import argparse
import json
from pathlib import Path

import cv2

from .profiling import profile_pipeline
from .data import load_image
from .morphology import inspection_decision


def main():
    parser = argparse.ArgumentParser(
        description="Segment crack pixels in a concrete-surface image."
    )
    parser.add_argument("image", help="Path to an RGB or grayscale image")
    parser.add_argument(
        "--pipeline", choices=["A", "B", "C"], default=None,
        help="Override the pipeline saved in the config file."
    )
    parser.add_argument(
        "--config", default="configs/final_config.json",
        help="Path to the final pipeline configuration JSON."
    )
    parser.add_argument("--output", default="prediction.png")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        parser.error(f"Configuration file not found: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    pipeline_name = args.pipeline or cfg.get("pipeline", "B")

    try:
        _, image = load_image(args.image, cfg.get("max_side", 1024))
    except ValueError as exc:
        parser.error(str(exc))

    prediction, _, measurement, stage_times = profile_pipeline(
        image, pipeline_name, cfg
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), prediction * 255):
        raise OSError(f"Could not write prediction to: {output_path}")

    print({
        "pipeline": pipeline_name,
        "output": str(output_path),
        **measurement,
        **inspection_decision(prediction),
        "stage_times_seconds": stage_times,
    })


if __name__ == "__main__":
    main()
