"""Render the already-ranked test cases for inspection, without tuning or scoring."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_pair
from src.pipeline import run_pipeline
from src.segmentation import gradient_masks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/failure_figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path("configs/final_config.json").read_text())
    ranked = pd.read_csv("experiments/worst_test_cases_top20.csv")
    manifest = pd.read_csv("test_set.csv").set_index("image")
    for _, row in ranked.iterrows():
        name = row["image"]
        rgb, gray, truth = load_pair(args.dataset_root, name, manifest.loc[name, "mask"])
        prediction, stages, _ = run_pipeline(gray, config["pipeline"], config)
        panels = [("Input", rgb), ("Ground truth", truth)]
        panels.extend((key, value) for key, value in stages.items()
                      if key != "prediction")
        if "median" in stages:
            panels.append(("Sobel mask", gradient_masks(stages["median"])["sobel"]))
        panels.append(("Final mask", prediction))
        fig, axes = plt.subplots(2, (len(panels) + 1) // 2, figsize=(15, 7))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (title, image) in zip(axes.flat, panels):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
            ax.set_title(title)
        fig.suptitle(f"{name}: historical IoU {row['IoU']:.4f}")
        fig.tight_layout()
        fig.savefig(args.output / (Path(name).stem + ".png"), dpi=120)
        plt.close(fig)

if __name__ == "__main__":
    main()
