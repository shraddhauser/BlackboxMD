"""Predict pneumonia from one chest X-ray and return a Grad-CAM image.

    from models.xray.infer import predict
    result = predict("some_xray.jpeg")
    result["prediction"], result["probability"], result["gradcam"].save("cam.png")

Command line:  python models/xray/infer.py some_xray.jpeg --out cam.png
"""

import argparse
import os
from pathlib import Path

import torch

try:
    from .common import CLASS_NAMES, POSITIVE_INDEX, WEIGHTS_PATH, build_model, eval_transform, load_rgb, make_gradcam
except ImportError:
    from common import CLASS_NAMES, POSITIVE_INDEX, WEIGHTS_PATH, build_model, eval_transform, load_rgb, make_gradcam

_cache = {}


def load_model(weights_path=None, device=None):
    """Load (and cache) the checkpoint written by train.py."""
    weights_path = Path(weights_path or os.environ.get("XRAY_WEIGHTS") or WEIGHTS_PATH)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    key = (str(weights_path.resolve()), str(device))
    if key not in _cache:
        if not weights_path.is_file():
            raise FileNotFoundError(f"No weights at {weights_path}. Train first (models/xray/train.py).")
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        model = build_model(ckpt["arch"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        _cache[key] = (model, ckpt)
    return _cache[key]


def predict(image_path, weights_path=None):
    """Return {"prediction", "probability", "pneumonia_probability", "gradcam"} for one image.

    prediction: "NORMAL" or "PNEUMONIA" (pneumonia if its probability >= the checkpoint's threshold, 0.5)
    probability: model probability of the predicted class (0-1)
    pneumonia_probability: model probability of PNEUMONIA (0-1)
    cam: Grad-CAM map (2D float array in [0, 1], same size as the overlay)
    gradcam: PIL image, Grad-CAM for the predicted class over the 224x224 input
    """
    model, ckpt = load_model(weights_path)
    device = next(model.parameters()).device
    image = load_rgb(image_path)
    with torch.no_grad():
        probs = torch.softmax(model(eval_transform()(image).unsqueeze(0).to(device)), dim=1)[0].cpu()
    p_pos = float(probs[POSITIVE_INDEX])
    index = POSITIVE_INDEX if p_pos >= ckpt.get("threshold", 0.5) else 1 - POSITIVE_INDEX
    overlay, cam = make_gradcam(model, ckpt["arch"], image, index, return_cam=True)
    return {
        "prediction": CLASS_NAMES[index],
        "probability": float(probs[index]),
        "pneumonia_probability": p_pos,
        "gradcam": overlay,
        "cam": cam,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Predict one chest X-ray")
    ap.add_argument("image")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default="gradcam.png", help="where to save the Grad-CAM image")
    a = ap.parse_args()
    r = predict(a.image, a.weights)
    r["gradcam"].save(a.out)
    print(f"{r['prediction']} (probability {r['probability']:.3f}, pneumonia {r['pneumonia_probability']:.3f}); "
          f"Grad-CAM saved to {a.out}")
