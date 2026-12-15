"""Classify one 2D lung CT slice and return a Grad-CAM image (same interface as models/xray/infer.py).

    from models.ct.infer import predict
    result = predict("slice.png")
    result["prediction"], result["probability"], result["gradcam"].save("cam.png")

Command line:
    python models/ct/infer.py --download-weights      # once: fetch densenet121_v2.pth (SHA256 checked)
    python models/ct/infer.py slice.png --out cam.png
"""

import argparse
import os
from pathlib import Path

import torch

try:
    from .common import (CLASS_NAMES, IMAGE_SIZE, build_model, default_weights_path, download_weights,
                         eval_transform, get_temperature, load_rgb, make_gradcam)
    from .standardize import standardize
except ImportError:
    from common import (CLASS_NAMES, IMAGE_SIZE, build_model, default_weights_path, download_weights,
                        eval_transform, get_temperature, load_rgb, make_gradcam)
    from standardize import standardize

_cache = {}


def load_model(weights_path=None, device=None):
    """Load (and cache) a checkpoint; returns (model, class_names, temperature, image_size, preprocess).

    Default: densenet121_v3.pth if present (standardised input, 224 px), else BlackboxMD's densenet121_v2.pth."""
    weights_path = Path(weights_path or os.environ.get("CT_WEIGHTS") or default_weights_path())
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    key = (str(weights_path.resolve()), str(device))
    if key not in _cache:
        if not weights_path.is_file():
            raise FileNotFoundError(f"No weights at {weights_path}. Run: python models/ct/infer.py --download-weights")
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        class_names = list(ckpt.get("class_names", CLASS_NAMES))
        model = build_model(len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        _cache[key] = (model, class_names, get_temperature(weights_path), int(ckpt.get("image_size", IMAGE_SIZE)),
                       ckpt.get("preprocess"))
    return _cache[key]


def predict(image_path, weights_path=None):
    """Return {"prediction", "probability", "probabilities", "gradcam"} for one CT slice.

    prediction: one of adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma
    probability: probability of the predicted class (0-1), softmax after temperature scaling
    probabilities: dict class -> probability
    cam: Grad-CAM map (2D float array in [0, 1], same size as the overlay)
    gradcam: PIL image, Grad-CAM for the predicted class over the 256x256 input
    """
    model, class_names, temperature, size, preprocess = load_model(weights_path)
    device = next(model.parameters()).device
    image = load_rgb(image_path)
    if preprocess == "standardize_v1":  # v3: body only, black background, body filling the frame
        image = standardize(image)
    with torch.no_grad():
        logits = model(eval_transform(size)(image).unsqueeze(0).to(device))[0].cpu()
    probs = torch.softmax(logits / temperature, dim=0)
    index = int(probs.argmax())
    overlay, cam = make_gradcam(model, image, index, return_cam=True, size=size)
    return {
        "prediction": class_names[index],
        "probability": float(probs[index]),
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)},
        "gradcam": overlay,
        "cam": cam,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Classify one lung CT slice")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default="gradcam.png", help="where to save the Grad-CAM image")
    ap.add_argument("--download-weights", action="store_true", help="download densenet121_v2.pth and exit")
    a = ap.parse_args()
    if a.download_weights:
        print("saved", download_weights())
        raise SystemExit(0)
    if not a.image:
        ap.error("give an image path, or --download-weights")
    r = predict(a.image, a.weights)
    r["gradcam"].save(a.out)
    print(f"{r['prediction']} (probability {r['probability']:.3f}); Grad-CAM saved to {a.out}")
