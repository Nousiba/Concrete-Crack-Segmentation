from pathlib import Path
import time
import numpy as np
import pandas as pd
import cv2
from .data import load_pair, add_gaussian_noise, add_salt_pepper_noise
from .metrics import iou_score, precision_recall, mse, psnr
from .pipeline import run_pipeline
from .segmentation import global_mask, otsu_mask
from .morphology import refine
from .restoration import restore
from .frequency import frequency_filter

def evaluate_pipeline(dataset_root, split_df, pipeline_name, config=None,
                      max_side=1024, author="team", split_name="development"):
    records = []
    for _, row in split_df.iterrows():
        _, gray, truth = load_pair(dataset_root, row.image, row.mask, max_side)
        start = time.perf_counter()
        pred, _, measurement = run_pipeline(gray, pipeline_name, config)
        elapsed = time.perf_counter() - start
        precision, recall = precision_recall(truth, pred)
        records.append({"image": row.image, "pipeline": pipeline_name,
                        "IoU": iou_score(truth, pred), "precision": precision,
                        "recall": recall, "time_s": elapsed,
                        **measurement})
    df = pd.DataFrame(records)
    df.to_csv(f"{split_name}_pipeline_{pipeline_name}_per_image.csv", index=False)
    return df

def summary_table(results):
    rows = []
    for name, df in results.items():
        ious = df["IoU"]
        best_idx, worst_idx = ious.idxmax(), ious.idxmin()
        rows.append({"method": name, "mean_IoU": ious.mean(),
                     "std_IoU": ious.std(ddof=1),
                     "best_IoU": ious.loc[best_idx],
                     "best_image": df.loc[best_idx, "image"],
                     "worst_IoU": ious.loc[worst_idx],
                     "worst_image": df.loc[worst_idx, "image"],
                     "mean_precision": df["precision"].mean(),
                     "mean_recall": df["recall"].mean(),
                     "mean_time_s": df["time_s"].mean()})
    return pd.DataFrame(rows)

def restoration_experiment(dataset_root, split_df, max_side=1024):
    rows = []
    for _, row in split_df.iterrows():
        _, gray, _ = load_pair(dataset_root, row.image, row.mask, max_side)
        for noise_name in ["gaussian", "salt_pepper"]:
            for level in [10, 20, 30]:
                for seed in [11, 22, 33]:
                    if noise_name == "gaussian":
                        noisy = add_gaussian_noise(gray, level, seed)
                    else:
                        noisy = add_salt_pepper_noise(gray, level / 100.0, seed)
                    for method in ["mean", "gaussian", "median"]:
                        start = time.perf_counter()
                        restored = restore(noisy, method, 3)
                        elapsed = time.perf_counter() - start
                        rows.append({"image": row.image, "noise": noise_name,
                                     "level": level, "seed": seed, "filter": method,
                                     "MSE": mse(gray, restored), "PSNR": psnr(gray, restored),
                                     "time_s": elapsed})
    return pd.DataFrame(rows)


def evaluate_noise_robustness(dataset_root, split_df, pipeline_name, config=None,
                              levels=(10, 20, 30), seeds=(11, 22, 33),
                              max_side=1024):
    """Evaluate a frozen segmentation pipeline under controlled noise.

    Use the development split for this experiment so the held-out test set
    remains untouched. Gaussian levels are standard deviations in intensity
    units; salt_pepper levels are percentages of corrupted pixels.
    """
    rows = []
    for _, row in split_df.iterrows():
        _, clean, truth = load_pair(dataset_root, row.image, row.mask, max_side)
        for noise_name in ("gaussian", "salt_pepper"):
            for level in levels:
                for seed in seeds:
                    if noise_name == "gaussian":
                        noisy = add_gaussian_noise(clean, level, seed)
                    else:
                        noisy = add_salt_pepper_noise(clean, level / 100.0, seed)
                    start = time.perf_counter()
                    prediction, _, _ = run_pipeline(noisy, pipeline_name, config)
                    elapsed = time.perf_counter() - start
                    precision, recall = precision_recall(truth, prediction)
                    rows.append({
                        "image": row.image, "pipeline": pipeline_name,
                        "noise": noise_name, "level": level, "seed": seed,
                        "IoU": iou_score(truth, prediction),
                        "precision": precision, "recall": recall,
                        "time_s": elapsed
                    })
    return pd.DataFrame(rows)


def summarize_noise_robustness(results):
    """Return mean and sample standard deviation across images and seeds."""
    metrics = ["IoU", "precision", "recall", "time_s"]
    return (results.groupby(["pipeline", "noise", "level"])[metrics]
            .agg(["mean", "std"]).reset_index())
