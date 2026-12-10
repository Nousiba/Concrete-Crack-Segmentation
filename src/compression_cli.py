"""Measure lossless compression of the frozen pipeline's output masks.

Runs the frozen configuration over one split, compresses every prediction mask
with run-length encoding and with Huffman coding, decodes both back and
verifies the round trip, then writes per-image and summary CSV files.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .compression import (
    huffman_decode, huffman_encode, measure, rle_decode, rle_encode
)
from .data import load_pair, read_split
from .pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Measure lossless compression of prediction masks."
    )
    parser.add_argument("--dataset-root", required=True,
                        help="Folder containing rgb/ and BW/ subfolders.")
    parser.add_argument("--split-csv", default="test_set.csv",
                        help="CSV manifest with image and mask columns.")
    parser.add_argument("--split-name", default="test",
                        help="Label recorded in the output tables.")
    parser.add_argument("--config", default="configs/final_config.json",
                        help="Frozen pipeline configuration JSON.")
    parser.add_argument("--output-dir", default="experiments/bonus",
                        help="Folder for the per-image and summary CSV files.")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    pipeline_name = config.get("pipeline", "B")
    split = read_split(args.dataset_root, args.split_csv)

    rows = []
    for _, row in split.iterrows():
        _, gray, _ = load_pair(
            args.dataset_root, row["image"], row["mask"], 1024
        )
        prediction, _, _ = run_pipeline(gray, pipeline_name, config)
        sizes = measure(prediction)
        lossless = (
            np.array_equal(rle_decode(rle_encode(prediction)), prediction)
            and np.array_equal(
                huffman_decode(huffman_encode(prediction)), prediction
            )
        )
        rows.append({"image": row["image"], "lossless": bool(lossless),
                     **sizes})

    results = pd.DataFrame(rows)
    if not results["lossless"].all():
        raise RuntimeError("a mask failed the lossless round trip")

    summary = {
        "split": args.split_name,
        "pipeline": pipeline_name,
        "smoothing_kernel": int(config.get("smoothing_kernel", 5)),
        "images": len(results),
        "pixels_total": int(results["pixels"].sum()),
        "crack_fraction_mean": float(
            (results["crack_pixels"] / results["pixels"]).mean()
        ),
        "uint8_bytes_total": int(results["uint8_bytes"].sum()),
        "packed_bytes_total": int(results["packed_bytes"].sum()),
        "rle_bytes_total": int(results["rle_bytes"].sum()),
        "huffman_bytes_total": int(results["huffman_bytes"].sum()),
        "rle_bits_per_pixel_mean": float(results["rle_bits_per_pixel"].mean()),
        "huffman_bits_per_pixel_mean": float(
            results["huffman_bits_per_pixel"].mean()
        ),
        "rle_ratio_vs_packed_overall": float(
            results["packed_bytes"].sum() / results["rle_bytes"].sum()
        ),
        "huffman_ratio_vs_packed_overall": float(
            results["packed_bytes"].sum() / results["huffman_bytes"].sum()
        ),
        "rle_ratio_vs_uint8_overall": float(
            results["uint8_bytes"].sum() / results["rle_bytes"].sum()
        ),
        "huffman_ratio_vs_uint8_overall": float(
            results["uint8_bytes"].sum() / results["huffman_bytes"].sum()
        ),
        "huffman_gain_over_rle": float(
            results["rle_bytes"].sum() / results["huffman_bytes"].sum()
        ),
        "lossless_verified_images": int(results["lossless"].sum()),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = output_dir / f"compression_{args.split_name}_per_image.csv"
    summary_path = output_dir / f"compression_{args.split_name}_summary.csv"
    results.to_csv(per_image_path, index=False)
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"Per-image results: {per_image_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
