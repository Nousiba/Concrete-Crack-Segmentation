"""Regenerate experiments/numpy_verification_phase3.csv.

Every NumPy implementation in src/numpy_ops.py is run beside the OpenCV
function that does the same job, on one real image from report/figures, and
the largest absolute difference between the two results is recorded.

Usage:
    python experiments/verify_numpy_ops.py [image]

The default image is report/figures/analysis.png. The script needs only
NumPy and OpenCV, which are already in requirements.txt.
"""
import argparse
import csv
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from numpy_ops import (  # noqa: E402
    numpy_contrast_stretch,
    numpy_dilate,
    numpy_erode,
    numpy_gaussian_filter_reflect,
    numpy_global_threshold,
    numpy_iou_score,
    numpy_mean_filter_reflect,
    numpy_median_filter_reflect,
    numpy_negative,
    numpy_sobel_magnitude,
)

ROWS = []


def record(operation, reference, ours, theirs, note="", scale=1):
    """Compare two results and append one row for the verification table."""
    ours = np.asarray(ours).astype(np.int64)
    theirs = np.asarray(theirs).astype(np.int64)
    difference = int(round(np.abs(ours - theirs).max() * scale))
    ROWS.append(
        {
            "operation": operation,
            "reference_library": reference,
            "match": "True" if difference == 0 else "False",
            "max_absolute_difference": difference,
            "note": note,
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = pathlib.Path(__file__).resolve().parents[1]
    parser.add_argument(
        "image",
        nargs="?",
        default=str(root / "report" / "figures" / "analysis.png"),
        help="grayscale or colour image used for the comparison",
    )
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit("Could not read the image: " + args.image)
    image = image.astype(np.uint8)

    thresholded = (numpy_global_threshold(image, 127) * 255).astype(np.uint8)
    _, reference = cv2.threshold(image, 126, 255, cv2.THRESH_BINARY_INV)
    record(
        "global threshold",
        "cv2.threshold",
        thresholded,
        reference,
        "numpy returns 1 where image < 127, which is <= 126",
    )

    truth = (image < 100).astype(np.uint8)
    prediction = (image < 140).astype(np.uint8)
    intersection = cv2.countNonZero(cv2.bitwise_and(truth, prediction))
    union = cv2.countNonZero(cv2.bitwise_or(truth, prediction))
    reference_iou = 1.0 if union == 0 else intersection / union
    record(
        "IoU score",
        "cv2.bitwise_and / cv2.bitwise_or",
        numpy_iou_score(truth, prediction),
        reference_iou,
        "difference shown in thousandths",
        scale=1000,
    )

    record("negative", "cv2.bitwise_not", numpy_negative(image), cv2.bitwise_not(image))
    record(
        "contrast stretch",
        "cv2.normalize (NORM_MINMAX)",
        numpy_contrast_stretch(image),
        cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX),
    )
    record(
        "3x3 mean filter",
        "cv2.blur, BORDER_REFLECT",
        numpy_mean_filter_reflect(image, 3),
        cv2.blur(image, (3, 3), borderType=cv2.BORDER_REFLECT),
    )
    record(
        "3x3 median filter",
        "cv2.medianBlur",
        numpy_median_filter_reflect(image, 3),
        cv2.medianBlur(image, 3),
        "numpy pads by replicating the edge pixel, which is what cv2.medianBlur does",
    )
    record(
        "3x3 gaussian filter",
        "cv2.GaussianBlur, BORDER_REFLECT",
        numpy_gaussian_filter_reflect(image, 3, 1.0),
        cv2.GaussianBlur(image, (3, 3), 1.0, borderType=cv2.BORDER_REFLECT),
        "single grey level, because the two round the float result differently",
    )

    source = image.astype(np.float64)
    gradient_x = cv2.Sobel(source, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    gradient_y = cv2.Sobel(source, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    record(
        "sobel magnitude",
        "cv2.Sobel, BORDER_REFLECT",
        numpy_sobel_magnitude(image),
        np.hypot(gradient_x, gradient_y),
        "difference shown in thousandths",
        scale=1000,
    )

    mask = (image < 110).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    record(
        "binary dilation",
        "cv2.dilate, constant 0 border",
        numpy_dilate(mask, kernel),
        cv2.dilate(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0),
    )
    record(
        "binary erosion",
        "cv2.erode, constant 1 border",
        numpy_erode(mask, kernel),
        cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1),
    )

    destination = pathlib.Path(__file__).resolve().parent / "numpy_verification_phase3.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)

    width = max(len(row["operation"]) for row in ROWS)
    for row in ROWS:
        print(
            row["operation"].ljust(width),
            row["match"].rjust(5),
            str(row["max_absolute_difference"]).rjust(4),
            row["reference_library"],
        )
    print("\nwrote", destination, "for", image.shape, "on", args.image)


if __name__ == "__main__":
    main()
