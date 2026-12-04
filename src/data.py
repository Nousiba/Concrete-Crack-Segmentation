from pathlib import Path
import csv
import cv2
import numpy as np


def load_image(image_path, max_side=1024, grayscale=False):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))

    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return image


def load_mask(mask_path, target_size=None):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")

    if target_size is not None:
        mask = cv2.resize(
            mask,
            target_size,
            interpolation=cv2.INTER_NEAREST
        )

    mask = (mask > 0).astype(np.uint8)
    return mask


def load_dataset(csv_path, rgb_dir, mask_dir, max_side=1024):
    samples = []

    with open(csv_path, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_path = Path(rgb_dir) / row["image"]
            mask_path = Path(mask_dir) / row["mask"]

            image = load_image(image_path, max_side=max_side)

            height, width = image.shape[:2]
            mask = load_mask(mask_path, target_size=(width, height))

            samples.append({
                "image": image,
                "mask": mask,
                "image_name": row["image"]
            })

    return samples
