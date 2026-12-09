"""Morphological refinement, hole filling and connected-component measurement."""
import cv2
import numpy as np
from scipy import ndimage as ndi

def structuring_element(size=3, shape="ellipse"):
    """Build a structuring element of the given size and shape."""
    shape_map = {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS,
                 "ellipse": cv2.MORPH_ELLIPSE}
    return cv2.getStructuringElement(shape_map[shape], (size, size))

def refine(mask, size=3, shape="ellipse", min_area=8):
    """Open, close, fill holes and drop small components from a mask."""
    binary = (mask > 0).astype(np.uint8)
    kernel = structuring_element(size, shape)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    filled = ndi.binary_fill_holes(closed > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        filled.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(binary)
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == idx] = 1
    return cleaned

def component_table(mask):
    """Return one row per connected component with area and bounding box."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8)
    rows = []
    for idx in range(1, count):
        x, y, w, h, area = stats[idx]
        rows.append({"component": idx, "area_pixels": int(area),
                     "x": int(x), "y": int(y), "width": int(w),
                     "height": int(h),
                     "centroid_x": float(centroids[idx, 0]),
                     "centroid_y": float(centroids[idx, 1])})
    return rows
