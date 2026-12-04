import cv2
import numpy as np


def create_kernel(size=3, shape="rect"):
    if size <= 0:
        raise ValueError("Size must be positive")

    shapes = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS
    }

    if shape not in shapes:
        raise ValueError("Unknown kernel shape")

    return cv2.getStructuringElement(
        shapes[shape], (size, size)
    )


def erosion(mask, size=3, shape="rect"):
    kernel = create_kernel(size, shape)
    return cv2.erode(mask, kernel)


def dilation(mask, size=3, shape="rect"):
    kernel = create_kernel(size, shape)
    return cv2.dilate(mask, kernel)


def opening(mask, size=3, shape="rect"):
    kernel = create_kernel(size, shape)
    return cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )


def closing(mask, size=3, shape="rect"):
    kernel = create_kernel(size, shape)
    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )


def fill_holes(mask):
    binary = (mask > 0).astype(np.uint8) * 255

    flood_filled = binary.copy()
    h, w = binary.shape

    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    cv2.floodFill(
        flood_filled,
        flood_mask,
        (0, 0),
        255
    )

    holes = cv2.bitwise_not(flood_filled)

    return cv2.bitwise_or(binary, holes)


def remove_small_objects(mask, min_size=20):
    binary = (mask > 0).astype(np.uint8)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    )

    result = np.zeros_like(binary)

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_size:
            result[labels == i] = 255

    return result


def measure_components(mask):
    binary = (mask > 0).astype(np.uint8)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    )

    components = []

    for i in range(1, count):
        components.append({
            "area": int(stats[i, cv2.CC_STAT_AREA]),
            "bbox": [
                int(stats[i, cv2.CC_STAT_LEFT]),
                int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]),
                int(stats[i, cv2.CC_STAT_HEIGHT])
            ]
        })

    return components
