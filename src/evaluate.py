import numpy as np
from .pipeline import run_pipeline
from .metrics import calculate_iou


def evaluate_image(image, ground_truth, pipeline_name):
    predicted_mask = run_pipeline(image, pipeline_name)

    iou = calculate_iou(
        predicted_mask,
        ground_truth
    )

    return {
        "pipeline": pipeline_name,
        "iou": float(iou)
    }


def evaluate_all(image_mask_pairs, pipeline_name):
    results = []

    for image, ground_truth in image_mask_pairs:
        result = evaluate_image(
            image,
            ground_truth,
            pipeline_name
        )
        results.append(result["iou"])

    return {
        "pipeline": pipeline_name,
        "mean_iou": float(np.mean(results)),
        "std_iou": float(np.std(results)),
        "best_iou": float(np.max(results)),
        "worst_iou": float(np.min(results))
    }
