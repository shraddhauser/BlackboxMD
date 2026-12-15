"""Make CT slices from different sources look alike before the model sees them.

Why: in the Kaggle "Chest CT-Scan images" dataset the cancer classes and the normal class come from different sources
(cancer slices are zoomed in on a black background; normal slices show the whole chest at another contrast). The v2
model learned that style instead of the disease: a whole-chest slice with a grey background was called "normal" even
with a large visible mass, and its Grad-CAM pointed at the scanner table.

What this does, for every slice (training and inference alike):
1. grey scale;
2. find the body: pixels clearly brighter than the background, largest connected region, holes filled (this drops the
   scanner table, text and the background);
3. set everything outside the body to black;
4. crop to the body and pad to a square, so the body always fills the frame the same way (removes zoom differences);
5. stretch the contrast inside the body to its 1st-99th percentile (removes window/brightness differences).
"""

import numpy as np
from PIL import Image
from scipy import ndimage

VERSION = "standardize_v1"


def body_mask(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    border = np.concatenate([gray[: h // 50 + 1].ravel(), gray[-(h // 50 + 1):].ravel(),
                             gray[:, : w // 50 + 1].ravel(), gray[:, -(w // 50 + 1):].ravel()])
    background = float(np.median(border))
    spread = float(np.percentile(gray, 99)) - background
    mask = gray > background + max(20.0, 0.15 * spread)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.ones_like(gray, dtype=bool)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    mask = ndimage.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))
    if mask.mean() < 0.10:  # nothing sensible found: keep the whole image
        return np.ones_like(gray, dtype=bool)
    return mask


def standardize(image: Image.Image) -> Image.Image:
    """Any CT slice image -> RGB image: body only, black background, body filling a square frame, stretched contrast."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mask = body_mask(gray)
    inside = gray[mask]
    lo, hi = np.percentile(inside, [1, 99])
    out = np.clip((gray - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    out[~mask] = 0
    ys, xs = np.where(mask)
    out = out[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    side = max(out.shape)
    square = np.zeros((side, side), dtype=np.float32)
    y0, x0 = (side - out.shape[0]) // 2, (side - out.shape[1]) // 2
    square[y0: y0 + out.shape[0], x0: x0 + out.shape[1]] = out
    return Image.fromarray(square.astype(np.uint8)).convert("RGB")


def restyle(image: Image.Image, background: int = 70, zoom_out: float = 0.25, brighten: float = 1.3) -> Image.Image:
    """The opposite, for testing only: give a slice the 'other source' look (grey background, smaller body in a larger
    frame, brighter). A model that reads the disease should give the same answer before and after."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mask = body_mask(gray)
    body = np.clip(gray * brighten, 0, 255)
    body[~mask] = background
    h, w = body.shape
    ph, pw = int(h * zoom_out), int(w * zoom_out)
    canvas = np.full((h + 2 * ph, w + 2 * pw), background, dtype=np.float32)
    canvas[ph: ph + h, pw: pw + w] = body
    return Image.fromarray(canvas.astype(np.uint8)).convert("RGB")
