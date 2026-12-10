"""Dataset loading and reproducible degradation for concrete crack images."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def prepare_rgb(rgb, max_side=1024):
    """Resize RGB consistently and return the RGB and grayscale arrays."""
    if max_side is not None and max_side <= 0:
        raise ValueError("max_side must be positive or None")
    height, width = rgb.shape[:2]
    if max_side is not None:
        scale = min(1.0, float(max_side) / max(height, width))
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def load_image(path, max_side=1024):
    """Read an image with the same preparation as a dataset pair."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read input image: {path}")
    return prepare_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_side)


def load_pair(dataset_root, image_name, mask_name, max_side=1024):
    """Load one RGB image/mask pair and return RGB, grayscale, and binary mask."""
    if max_side is not None and max_side <= 0:
        raise ValueError("max_side must be a positive integer or None")

    root = Path(dataset_root)
    image_path = root / "rgb" / str(image_name)
    mask_path = root / "BW" / str(mask_name)
    if not image_path.exists():
        raise FileNotFoundError(f"RGB image not found: {image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Ground-truth mask not found: {mask_path}")

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if bgr is None or raw_mask is None:
        raise ValueError(f"Could not decode pair: {image_name}, {mask_name}")
    if bgr.shape[:2] != raw_mask.shape:
        raise ValueError(
            f"Image/mask dimensions differ for {image_name}: "
            f"{bgr.shape[:2]} vs {raw_mask.shape}"
        )

    rgb, gray = prepare_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_side)
    if raw_mask.shape != gray.shape:
        raw_mask = cv2.resize(
            raw_mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    mask = (raw_mask > 0).astype(np.uint8)
    return rgb.astype(np.uint8), gray.astype(np.uint8), mask


def read_split(dataset_root, split_csv):
    """Read a split manifest and validate its required columns."""
    del dataset_root  # Kept for backward compatibility with notebook calls.
    df = pd.read_csv(split_csv)
    required = {"image", "mask"}
    if not required.issubset(df.columns):
        raise ValueError(f"{split_csv} must contain columns: image, mask")
    if df.empty:
        raise ValueError(f"{split_csv} contains no image/mask pairs")
    if df[["image", "mask"]].isna().any().any():
        raise ValueError(f"{split_csv} contains empty image or mask names")
    return df


def add_gaussian_noise(image, sigma, seed=42):
    """Add reproducible zero-mean Gaussian noise to a grayscale image."""
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount, seed=42):
    """Corrupt an exact fraction of grayscale pixels without replacement."""
    if image.ndim != 2:
        raise ValueError("Salt-and-pepper noise expects a 2D grayscale image")
    if not 0 <= amount <= 1:
        raise ValueError("amount must be between 0 and 1")

    rng = np.random.default_rng(seed)
    out = image.copy()
    pixel_count = out.size
    noisy_count = int(round(amount * pixel_count))
    if noisy_count == 0:
        return out

    indices = rng.choice(pixel_count, size=noisy_count, replace=False)
    salt_count = (noisy_count + 1) // 2
    out.flat[indices[:salt_count]] = 255
    out.flat[indices[salt_count:]] = 0
    return out
