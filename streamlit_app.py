"""Concrete crack segmentation demo, single file, ready for Streamlit Cloud.

Classical digital image processing only, no learned model. The stages are the
frozen Pipeline B of the CSE281 project, inlined so the app needs nothing but
this file and the pinned packages:

    contrast stretch -> 7x7 median filter -> adaptive Gaussian threshold
    -> union with the Sobel edge mask -> binary crack mask + crack area

The configuration is the one behind the held-out test results in the project
report (median kernel 7, adaptive block 31, C = 5, images resized so the longest
side is at most 1024 px). Nothing is tuned in this app.
"""
import time

import cv2
import numpy as np
import streamlit as st

SMOOTHING_KERNEL = 7
ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C = 5
MAX_SIDE = 1024

DESCRIPTION = (
    "Classical image processing only, no learned model: contrast stretching, a "
    "7x7 median filter, adaptive Gaussian thresholding and a union with the "
    "Sobel edge map. Cracks are thin and low-contrast, so the mask also marks "
    "surface texture; treat the crack area as an estimate, not a measurement."
)


def contrast_stretch(image):
    """Stretch intensities linearly to the full 0-255 range."""
    low = float(image.min())
    high = float(image.max())
    if high <= low:
        return image.copy()
    return np.clip((image.astype(np.float32) - low) * 255.0 / (high - low),
                   0, 255).astype(np.uint8)


def adaptive_mask(gray, block_size=ADAPTIVE_BLOCK_SIZE, c=ADAPTIVE_C):
    """Adaptive Gaussian thresholding that keeps the dark side of the image."""
    block_size = max(3, int(block_size) | 1)
    result = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block_size, c)
    return result.astype(np.uint8)


def sobel_mask(gray):
    """Sobel edge mask, normalised and thresholded with Otsu."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    scaled = cv2.normalize(magnitude, None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    _, edge = cv2.threshold(scaled, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return edge.astype(np.uint8)


def segment_gray(gray):
    """Run the frozen Pipeline B on one grayscale image; returns a 0/1 mask."""
    enhanced = contrast_stretch(gray)
    denoised = cv2.medianBlur(enhanced, SMOOTHING_KERNEL)
    prediction = adaptive_mask(denoised)
    edges = sobel_mask(denoised)
    return np.logical_or(prediction, edges).astype(np.uint8)


def predict(image):
    """Segment one RGB image the way the project's loader prepares it.

    Takes an RGB uint8 array of any size. Resizes so the longest side is at
    most 1024 px with area interpolation, converts to grayscale and runs the
    frozen pipeline. Returns a dict with the 0/1 mask, the crack pixel count,
    the crack area percentage, the seconds it took, the resized RGB image and a
    red overlay.
    """
    if image is None:
        raise ValueError("no image supplied")
    array = np.asarray(image)
    if array.ndim == 2:
        rgb = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    elif array.ndim == 3 and array.shape[2] == 4:
        rgb = cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    elif array.ndim == 3 and array.shape[2] == 3:
        rgb = array[:, :, :3]
    else:
        raise ValueError("expected a 2-D or 3-channel image")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    height, width = rgb.shape[:2]
    scale = min(1.0, float(MAX_SIDE) / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    start = time.perf_counter()
    mask = segment_gray(gray)
    elapsed = time.perf_counter() - start

    overlay = rgb.copy()
    overlay[mask.astype(bool)] = (255, 0, 0)
    blended = cv2.addWeighted(rgb, 0.6, overlay, 0.4, 0)
    crack_pixels = int(mask.sum())
    return {
        "mask": mask,
        "crack_pixels": crack_pixels,
        "crack_area_percent": 100.0 * crack_pixels / mask.size,
        "seconds": elapsed,
        "image": rgb,
        "overlay": blended,
    }


def main():
    """Draw the page."""
    st.set_page_config(page_title="Concrete crack segmentation",
                       layout="wide")
    st.title("Concrete crack segmentation")
    st.write(DESCRIPTION)

    uploaded = st.file_uploader(
        "Upload a concrete surface photo",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
    )
    if uploaded is None:
        st.info("Choose an image to segment. Nothing is stored: the photo is "
                "processed in memory and not saved.")
        return

    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("That file could not be read as an image.")
        return

    result = predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    left, middle, right = st.columns(3)
    left.image(result["image"], caption="Input, resized", use_column_width=True)
    middle.image(result["overlay"], caption="Prediction overlay",
                 use_column_width=True)
    right.image(result["mask"] * 255, caption="Binary crack mask",
                use_column_width=True)

    first, second, third = st.columns(3)
    first.metric("Crack pixels", f"{result['crack_pixels']:,}")
    second.metric("Crack area", f"{result['crack_area_percent']:.2f}%")
    third.metric("Processing time", f"{result['seconds'] * 1000:.0f} ms")

    st.caption(
        f"Configuration: median kernel {SMOOTHING_KERNEL}, adaptive block "
        f"{ADAPTIVE_BLOCK_SIZE}, C = {ADAPTIVE_C}. The same frozen "
        "configuration produced the held-out test results in the project "
        "report."
    )

    ok, encoded = cv2.imencode(".png", result["mask"] * 255)
    if ok:
        st.download_button("Download the mask as PNG", encoded.tobytes(),
                           file_name="crack_mask.png", mime="image/png")


if __name__ == "__main__":
    main()
