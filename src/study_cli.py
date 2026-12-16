"""Run the development-only comparison studies and log every run.

    python -m src.study_cli --dataset-root DATA --author "Your Name" \
        --studies enhancement

Each study writes a per-image table, a summary table and, where it helps, a
figure to experiments/studies/, and appends one row per method to
experiments/experiment_log.csv. Only development_set.csv is accepted.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from . import enhancement as en
from . import studies
from .data import load_pair, read_split
from .frequency import centered_spectrum, frequency_filter
from .pipeline import run_pipeline
from .segmentation import gradient_masks

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STUDIES = ("enhancement", "restoration", "frequency", "detectors",
           "morphology", "resolution", "ranking", "noise")
LOG_COLUMNS = ["run_id", "date", "author", "pipeline", "stage", "method",
               "parameters", "random_seed", "processing_time_seconds",
               "metric_name", "metric_value", "images", "source"]


def load_samples(dataset_root, split, limit=None):
    """Load development images once; returns (name, gray, truth) tuples."""
    if limit and limit < len(split):
        split = split.sample(limit, random_state=42).sort_index()
    samples = []
    for _, row in split.iterrows():
        _, gray, truth = load_pair(dataset_root, row["image"], row["mask"])
        samples.append((row["image"], gray, truth))
    return samples


def summarize(table, keys, metric):
    """Mean over images, spread over images and, if present, over seeds."""
    numbers = [c for c in ("IoU", "precision", "recall", "MSE", "PSNR",
                           "time_s") if c in table]
    groups = table.groupby(keys, sort=False)
    summary = groups[numbers].mean().add_prefix("mean_")
    summary["std_over_images"] = groups[metric].std()
    summary["images"] = groups["image"].nunique()
    if "seed" in table:
        per_seed = table.groupby(keys + ["seed"], sort=False)[metric].mean()
        summary["std_over_seeds"] = per_seed.groupby(
            level=list(range(len(keys))), sort=False).std()
    return summary.reset_index()


def append_log(path, study, summary, keys, metric, author, seeds):
    """Append one log row per summary row, replacing earlier runs of it."""
    today = datetime.date.today().isoformat()
    rows = []
    for _, item in summary.iterrows():
        label = " | ".join(str(item[k]) for k in keys)
        rows.append({
            "run_id": f"study_{study}_{label}".replace(" ", "_"),
            "date": today, "author": author,
            "pipeline": item.get("pipeline", ""), "stage": study,
            "method": item.get("method", item.get("noise", "")),
            "parameters": "; ".join(f"{k}={item[k]}" for k in keys),
            "random_seed": ";".join(map(str, seeds)) if seeds else "",
            "processing_time_seconds": item["mean_time_s"],
            "metric_name": f"mean_{metric}",
            "metric_value": item[f"mean_{metric}"],
            "images": int(item["images"]), "source": "src.study_cli"})
    new = pd.DataFrame(rows, columns=LOG_COLUMNS)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        old = old[~old["run_id"].isin(new["run_id"])]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False)


def _panels(path, panels, columns):
    """Save titled grayscale panels on one figure."""
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(rows, columns, squeeze=False,
                                figsize=(3.4 * columns, 2.9 * rows))
    for axis in axes.flat:
        axis.axis("off")
    for axis, (title, image) in zip(axes.flat, panels):
        axis.imshow(image, cmap="gray")
        axis.set_title(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def save_figures(study, samples, output_dir):
    """Save the stage images that the summary numbers refer to."""
    name, gray, truth = samples[0]
    stem = Path(name).stem
    if study == "enhancement":
        figure, axes = plt.subplots(2, 6, figsize=(19, 5.6))
        shown = ("none", "negative", "log", "gamma_1.5", "contrast_stretch",
                 "histogram_equalization")
        for column, method in enumerate(shown):
            image = studies.ENHANCERS[method](gray)
            axes[0, column].imshow(image, cmap="gray", vmin=0, vmax=255)
            axes[0, column].set_title(method)
            axes[0, column].axis("off")
            axes[1, column].hist(image.ravel(), bins=256, range=(0, 255))
            axes[1, column].set_yticks([])
        figure.tight_layout()
        figure.savefig(output_dir / f"enhancement_{stem}.png", dpi=110)
        plt.close(figure)
    elif study == "frequency":
        base = en.contrast_stretch(gray)
        panels = [("input", base), ("spectrum before", centered_spectrum(base))]
        for kind in ("ideal_low", "butterworth_low", "gaussian_low"):
            image, _, _ = frequency_filter(base, kind, 35)
            panels += [(f"{kind}, D0=35", image),
                       (f"spectrum after {kind}", centered_spectrum(image))]
        _panels(output_dir / f"frequency_{stem}.png", panels, 4)
    elif study == "detectors":
        image = en.median_filter(en.contrast_stretch(gray), 7)
        panels = [("input", gray), ("ground truth", truth)]
        panels += list(gradient_masks(image).items())
        _panels(output_dir / f"detectors_{stem}.png", panels, 4)
    elif study == "morphology":
        _, stages, _ = run_pipeline(gray, "C", studies.BEST_C)
        panels = [("input", gray), ("ground truth", truth)]
        panels += [(k, v) for k, v in stages.items() if k != "prediction"]
        _panels(output_dir / f"pipeline_C_stages_{stem}.png", panels, 4)


def run_study(study, samples, config):
    """Run one study; returns (rows, summary keys, metric, seeds)."""
    if study == "restoration":
        return (studies.restoration_study(samples),
                ["noise", "level", "method"], "PSNR", studies.SEEDS)
    if study == "noise":
        return (studies.noise_study(samples, config["pipeline"], config),
                ["pipeline", "noise", "level"], "IoU", studies.SEEDS)
    simple = {"enhancement": (studies.enhancement_study,
                              ["method", "segmenter"]),
              "frequency": (studies.frequency_study, ["method", "cutoff"]),
              "detectors": (studies.detector_study, ["method"]),
              "morphology": (studies.morphology_study, ["method"]),
              "resolution": (studies.resolution_study,
                             ["method", "segmenter"]),
              "ranking": (studies.ranking_study, ["method"])}
    function, keys = simple[study]
    return function(samples), keys, "IoU", ()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", required=True,
                        help="Folder containing rgb/ and BW/.")
    parser.add_argument("--author", required=True,
                        help="The member who is actually running the study.")
    parser.add_argument("--studies", nargs="+", choices=STUDIES,
                        default=list(STUDIES))
    parser.add_argument("--split-csv", default="development_set.csv")
    parser.add_argument("--config", default="configs/final_config.json",
                        help="Frozen configuration for the noise study.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Use a fixed random subset of this many images.")
    parser.add_argument("--restoration-images", type=int, default=30,
                        help="Subset size for the slow restoration study.")
    parser.add_argument("--output-dir", default="experiments/studies")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    args = parser.parse_args()
    if Path(args.split_csv).name != "development_set.csv":
        parser.error("these studies run on development_set.csv only")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    split = read_split(args.dataset_root, args.split_csv)
    samples = load_samples(args.dataset_root, split, args.limit)
    print(f"Loaded {len(samples)} development images")

    for study in args.studies:
        subset = samples
        if study == "restoration" and len(samples) > args.restoration_images:
            order = np.random.default_rng(42).permutation(len(samples))
            subset = [samples[i] for i in
                      sorted(order[:args.restoration_images])]
        rows, keys, metric, seeds = run_study(study, subset, config)
        table = pd.DataFrame(rows)
        summary = summarize(table, keys, metric)
        if study == "ranking":
            summary = summary.sort_values("mean_IoU", ascending=False)
        table.to_csv(output_dir / f"{study}_per_image.csv", index=False)
        summary.to_csv(output_dir / f"{study}_summary.csv", index=False)
        append_log(Path(args.log), study, summary, keys, metric,
                   args.author, seeds)
        save_figures(study, subset, output_dir)
        print(f"\n== {study}: {len(subset)} images ==")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
