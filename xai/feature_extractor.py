"""
BLACKBOX MD — Attention-Map Feature Extraction
Module 5 of the BlackBoxMD-XAI pipeline.

Converts a raw XAI heatmap (Grad-CAM, Integrated Gradients, SHAP) into a few numbers in image
coordinates, which the template explanation module (Module 6) repeats in words.
"""

import numpy as np
from PIL import Image
import scipy.ndimage as ndi
from typing import Dict, Any, Tuple, Optional

IMAGE_SIZE = 256

def segment_lung_mask(image: Optional[Image.Image], target_size: Tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE)) -> Tuple[np.ndarray, int]:
    """
    Segment lung parenchyma from a chest CT scan slice.
    Uses adaptive density thresholding and thoracic geometry constraints.
    Returns a binary mask (H, W) where True indicates lung tissue, and total lung pixel count.

    Not used by the report: this is an unvalidated threshold heuristic that falls back to an ellipse,
    so it must not decide which part of the attention is reported.
    """
    h, w = target_size
    if image is None:
        # Fallback to an elliptical thoracic cavity approximation
        y, x = np.ogrid[:h, :w]
        mask = (((x - w / 2) ** 2) / (0.38 * w) ** 2 + ((y - h / 2) ** 2) / (0.38 * h) ** 2) <= 1.0
        return mask, int(mask.sum())

    resized = image.resize((w, h)).convert("L")  # PIL sizes are (width, height)
    arr = np.array(resized, dtype=np.float32)

    # 1. Torso field mask (elliptical inner rib cage boundary)
    y, x = np.ogrid[:h, :w]
    torso_mask = (((x - w / 2) ** 2) / (0.42 * w) ** 2 + ((y - h / 2) ** 2) / (0.42 * h) ** 2) <= 1.0

    # 2. Lung attenuation in CT (darker air-filled parenchyma, filtered from body tissue and scan background)
    lung_candidate = (arr < 135) & (arr > 12) & torso_mask

    # 3. Morphological cleanup using scipy.ndimage
    # Remove small noise and fill minor vessels
    struct = ndi.generate_binary_structure(2, 1)
    cleaned = ndi.binary_opening(lung_candidate, structure=struct, iterations=1)
    cleaned = ndi.binary_closing(cleaned, structure=struct, iterations=2)

    pixel_count = int(cleaned.sum())
    # Sanity guard: if segmentation is too small (<10% of image), use thoracic estimate
    if pixel_count < (h * w * 0.10):
        y, x = np.ogrid[:h, :w]
        cleaned = (((x - w / 2) ** 2) / (0.38 * w) ** 2 + ((y - h / 2) ** 2) / (0.38 * h) ** 2) <= 1.0
        pixel_count = int(cleaned.sum())

    return cleaned, pixel_count

def describe_image_location(cy: float, cx: float, h: int = IMAGE_SIZE, w: int = IMAGE_SIZE) -> Dict[str, str]:
    """
    Describe a point in image coordinates ("image top-left quadrant", "image top", "image center").

    "Left" and "top" mean the left and top of the image as displayed. A single 2D slice without
    orientation metadata cannot tell which patient side, lobe or level that is.
    """
    norm_x = cx / w  # 0.0 = image left, 1.0 = image right
    norm_y = cy / h  # 0.0 = image top, 1.0 = image bottom

    # Within 10% of a middle line, that axis is not called either side
    vertical = "top" if norm_y < 0.40 else "bottom" if norm_y > 0.60 else ""
    horizontal = "left" if norm_x < 0.40 else "right" if norm_x > 0.60 else ""
    if vertical and horizontal:
        location = f"image {vertical}-{horizontal} quadrant"
    else:
        location = f"image {vertical or horizontal or 'center'}"

    return {
        "location": location,
        "normalized_coords": f"x={norm_x:.2f}, y={norm_y:.2f}"
    }

def calculate_activation_concentration(mask: np.ndarray, cy: float, cx: float) -> Tuple[str, float]:
    """
    Measures how far the attended pixels spread around their centre.
    The score is a dispersion: lower means more concentrated.
    """
    y_indices, x_indices = np.where(mask)
    if len(y_indices) == 0:
        return "Spread out", 0.0

    std_y = np.std(y_indices)
    std_x = np.std(x_indices)
    radius = float(np.sqrt(std_x**2 + std_y**2))

    # Normalize radius by image dimension
    dispersion = radius / float(mask.shape[0])

    if dispersion < 0.12:
        return "Concentrated", round(dispersion, 3)
    elif dispersion < 0.22:
        return "Moderately spread", round(dispersion, 3)
    else:
        return "Spread out", round(dispersion, 3)

def extract_heatmap_features(heatmap: np.ndarray, threshold_ratio: float = 0.40) -> Optional[Dict[str, Any]]:
    """
    Describes where model attention lies on a 2D heatmap (H, W), in image coordinates:
    - location of the attention centre
    - attention area: share of the image at or above threshold_ratio of the map's peak
    - concentration of the attended pixels
    - centre and bounding box, in heatmap pixels

    Attention strength is not reported: maps are scaled to a peak of 1, so it would always be 1.
    Returns None for a flat map, which has no location.
    """
    if heatmap.ndim != 2:
        heatmap = np.squeeze(heatmap)
    if heatmap.ndim != 2:
        raise ValueError(f"Heatmap must be 2D array, got shape: {heatmap.shape}")

    h, w = heatmap.shape
    h_min, h_max = float(heatmap.min()), float(heatmap.max())
    if h_max <= h_min:
        return None
    norm_map = (heatmap - h_min) / (h_max - h_min)

    attended = norm_map >= threshold_ratio
    attended_pixels = int(attended.sum())
    area_pct = round(attended_pixels / (h * w) * 100.0, 1)

    # Weight coordinates by squared attention to focus on the strongest part
    cy, cx = ndi.center_of_mass((norm_map ** 2) * attended)
    cy, cx = float(cy), float(cx)
    place = describe_image_location(cy, cx, h=h, w=w)
    concentration, dispersion_score = calculate_activation_concentration(attended, cy, cx)

    y_indices, x_indices = np.where(attended)
    ymin, ymax = int(y_indices.min()), int(y_indices.max())
    xmin, xmax = int(x_indices.min()), int(x_indices.max())

    return {
        "location": place["location"],
        "attention_area_pct": area_pct,
        "attention_area_str": f"{area_pct:.1f}% of the image",
        "concentration": concentration,
        "dispersion_score": dispersion_score,
        "center_of_mass": {"y": round(cy, 1), "x": round(cx, 1)},
        "bounding_box": {"ymin": ymin, "xmin": xmin, "ymax": ymax, "xmax": xmax,
                         "width": max(1, xmax - xmin), "height": max(1, ymax - ymin)},
        "heatmap_size": {"height": h, "width": w},
        "attended_pixels": attended_pixels
    }
