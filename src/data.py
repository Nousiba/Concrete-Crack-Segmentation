from pathlib import Path
import cv2
import numpy as np
import pandas as pd

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def load_pair(dataset_root, image_name, mask_name, max_side=1024):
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
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = raw_mask.shape
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        raw_mask = cv2.resize(raw_mask, size, interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (raw_mask > 0).astype(np.uint8)
    return rgb.astype(np.uint8), gray.astype(np.uint8), mask

def read_split(dataset_root, split_csv):
    df = pd.read_csv(split_csv)
    required = {"image", "mask"}
    if not required.issubset(df.columns):
        raise ValueError(f"{split_csv} must contain columns: image, mask")
    return df

def add_gaussian_noise(image, sigma, seed=42):
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_salt_pepper_noise(image, amount, seed=42):
    rng = np.random.default_rng(seed)
    out = image.copy()
    n = int(amount * image.size)
    ys = rng.integers(0, image.shape[0], n)
    xs = rng.integers(0, image.shape[1], n)
    vals = rng.integers(0, 2, n) * 255
    out[ys, xs] = vals.astype(np.uint8)
    return out
