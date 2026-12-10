"""Morphological cleanup and connected-component reporting for binary crack masks.

Work package: morphological refinement and evaluation.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi

def structuring_element(size=3, shape="ellipse"):
    """Build a size by size structuring element.

    Takes the element size in pixels and a shape name, one of "rect",
    "cross" or "ellipse". Returns the OpenCV kernel array of that shape.
    """
    shape_map = {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS,
                 "ellipse": cv2.MORPH_ELLIPSE}
    return cv2.getStructuringElement(shape_map[shape], (size, size))

def refine(mask, size=3, shape="ellipse", min_area=8):
    """Clean a raw binary mask into a smaller, more plausible crack mask.

    Takes a mask of any numeric type plus the kernel size, kernel shape and the
    minimum component area to keep. The mask is opened, closed, hole-filled and
    then filtered by connected-component area. Returns a uint8 mask of the same
    height and width with values 0 and 1.
    """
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
    """Describe every connected foreground component of a mask.

    Takes a 2-D mask of any numeric type and labels it with 8-connectivity.
    Returns a list with one dict per component (label 1 upward) holding the
    component index, area in pixels, bounding box x/y/width/height and the
    centroid coordinates. The background is not included.
    """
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

