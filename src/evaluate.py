"""Development experiments and held-out test evaluation."""
from pathlib import Path
import time

import pandas as pd

from .data import load_pair, add_gaussian_noise, add_salt_pepper_noise
from .metrics import iou_score, precision_recall, mse, psnr
from .pipeline import run_pipeline
from .restoration import restore


def evaluate_pipeline(
    dataset_root,
    split_df,
    pipeline_name,
    config=None,
    max_side=1024,
    author="team",
    split_name="development",
    output_path=None,
):
    """Evaluate one fixed pipeline and optionally save per-image metrics."""
    del author  # Retained for compatibility with earlier notebook calls.
    records = []
    for _, row in split_df.iterrows():
        _, gray, truth = load_pair(
            dataset_root, row["image"], row["mask"], max_side
        )
        start = time.perf_counter()
        pred, _, measurement = run_pipeline(gray, pipeline_name, config)
        elapsed = time.perf_counter() - start
        precision, recall = precision_recall(truth, pred)
        records.append({
            "image": row["image"],
            "pipeline": pipeline_name,
            "IoU": iou_score(truth, pred),
            "precision": precision,
            "recall": recall,
            "time_s": elapsed,
            **measurement,
        })

    results = pd.DataFrame(records)
    destination = (
        Path(output_path)
        if output_path is not None
        else Path(f"{split_name}_pipeline_{pipeline_name}_per_image.csv")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination, index=False)
    return results


def summary_table(results):
    """Summarize per-image results for one or more methods."""
    rows = []
    for name, frame in results.items():
        if frame.empty:
            raise ValueError(f"No evaluation rows were produced for {name}")
        ious = frame["IoU"]
        best_idx, worst_idx = ious.idxmax(), ious.idxmin()
        rows.append({
            "method": name,
            "mean_IoU": ious.mean(),
            "std_IoU": ious.std(ddof=1),
            "best_IoU": ious.loc[best_idx],
            "best_image": frame.loc[best_idx, "image"],
            "worst_IoU": ious.loc[worst_idx],
            "worst_image": frame.loc[worst_idx, "image"],
            "mean_precision": frame["precision"].mean(),
            "mean_recall": frame["recall"].mean(),
            "mean_time_s": frame["time_s"].mean(),
        })
    return pd.DataFrame(rows)


def restoration_experiment(dataset_root, split_df, max_side=1024):
    """Compare restoration filters on controlled noisy development images."""
    rows = []
    for _, row in split_df.iterrows():
        _, gray, _ = load_pair(
            dataset_root, row["image"], row["mask"], max_side
        )
        for noise_name in ("gaussian", "salt_pepper"):
            for level in (10, 20, 30):
                for seed in (11, 22, 33):
                    if noise_name == "gaussian":
                        noisy = add_gaussian_noise(gray, level, seed)
                    else:
                        noisy = add_salt_pepper_noise(
                            gray, level / 100.0, seed
                        )
                    for method in ("mean", "gaussian", "median"):
                        start = time.perf_counter()
                        restored = restore(noisy, method, 3)
                        elapsed = time.perf_counter() - start
                        rows.append({
                            "image": row["image"],
                            "noise": noise_name,
                            "level": level,
                            "seed": seed,
                            "filter": method,
                            "MSE": mse(gray, restored),
                            "PSNR": psnr(gray, restored),
                            "time_s": elapsed,
                        })
    return pd.DataFrame(rows)


def evaluate_noise_robustness(
    dataset_root,
    split_df,
    pipeline_name,
    config=None,
    levels=(10, 20, 30),
    seeds=(11, 22, 33),
    max_side=1024,
):
    """Evaluate a frozen pipeline under controlled noise on a chosen split."""
    rows = []
    for _, row in split_df.iterrows():
        _, clean, truth = load_pair(
            dataset_root, row["image"], row["mask"], max_side
        )
        for noise_name in ("gaussian", "salt_pepper"):
            for level in levels:
                for seed in seeds:
                    if noise_name == "gaussian":
                        noisy = add_gaussian_noise(clean, level, seed)
                    else:
                        noisy = add_salt_pepper_noise(
                            clean, level / 100.0, seed
                        )
                    start = time.perf_counter()
                    prediction, _, _ = run_pipeline(
                        noisy, pipeline_name, config
                    )
                    elapsed = time.perf_counter() - start
                    precision, recall = precision_recall(truth, prediction)
                    rows.append({
                        "image": row["image"],
                        "pipeline": pipeline_name,
                        "noise": noise_name,
                        "level": level,
                        "seed": seed,
                        "IoU": iou_score(truth, prediction),
                        "precision": precision,
                        "recall": recall,
                        "time_s": elapsed,
                    })
    return pd.DataFrame(rows)


def summarize_noise_robustness(results):
    """Summarize robustness runs as mean and standard deviation over seeds.

    Each seed is first averaged over the images; std_over_seeds is the sample
    standard deviation of those per-seed means. std_over_images keeps the
    spread across images and seeds, which is a different and larger quantity.
    """
    keys = ["pipeline", "noise", "level"]
    per_seed = (results.groupby(keys + ["seed"])[
        ["IoU", "precision", "recall", "time_s"]].mean().reset_index())
    summary = per_seed.groupby(keys).agg(
        mean_IoU=("IoU", "mean"), std_over_seeds=("IoU", "std"),
        mean_precision=("precision", "mean"), mean_recall=("recall", "mean"),
        mean_time_s=("time_s", "mean"), seeds=("seed", "nunique"))
    summary["std_over_images"] = results.groupby(keys)["IoU"].std()
    return summary.reset_index()
