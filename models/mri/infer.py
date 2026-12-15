"""Classify one cardiac MRI (ACDC groups) and return a Grad-CAM image (same interface as models/xray/infer.py).

Input: the end-diastole 3D volume as NIfTI (.nii/.nii.gz; its middle short-axis slice is used), or a 2D image
of such a slice.

    from models.mri.infer import predict
    result = predict("patient101_frame01.nii.gz")
    result["prediction"], result["probability"], result["gradcam"].save("cam.png")

Command line:  python models/mri/infer.py patient101_frame01.nii.gz --out cam.png
"""

import argparse
import os
from pathlib import Path

import torch

try:
    from .common import CLASS_NAMES, WEIGHTS_PATH, build_model, eval_transform, load_input, make_gradcam
except ImportError:
    from common import CLASS_NAMES, WEIGHTS_PATH, build_model, eval_transform, load_input, make_gradcam

_cache = {}


def load_model(weights_path=None, device=None):
    """Load (and cache) the checkpoint written by train.py."""
    weights_path = Path(weights_path or os.environ.get("MRI_WEIGHTS") or WEIGHTS_PATH)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    key = (str(weights_path.resolve()), str(device))
    if key not in _cache:
        if not weights_path.is_file():
            raise FileNotFoundError(f"No weights at {weights_path}. Train first (models/mri/train.py).")
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        model = build_model(pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        _cache[key] = (model, list(ckpt.get("class_names", CLASS_NAMES)))
    return _cache[key]


def predict(image_path, weights_path=None):
    """Return {"prediction", "probability", "probabilities", "gradcam"} for one patient.

    prediction: one of NOR, MINF, DCM, HCM, RV
    probability: model probability of the predicted class (0-1)
    probabilities: dict class -> probability
    cam: Grad-CAM map (2D float array in [0, 1], same size as the overlay)
    gradcam: PIL image, Grad-CAM for the predicted class over the 224x224 input slice
    """
    model, class_names = load_model(weights_path)
    device = next(model.parameters()).device
    image = load_input(image_path)
    with torch.no_grad():
        probs = torch.softmax(model(eval_transform()(image).unsqueeze(0).to(device)), dim=1)[0].cpu()
    index = int(probs.argmax())
    overlay, cam = make_gradcam(model, image, index, return_cam=True)
    return {
        "prediction": class_names[index],
        "probability": float(probs[index]),
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)},
        "gradcam": overlay,
        "cam": cam,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Classify one cardiac MRI (ED volume or slice image)")
    ap.add_argument("image")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default="gradcam.png", help="where to save the Grad-CAM image")
    a = ap.parse_args()
    r = predict(a.image, a.weights)
    r["gradcam"].save(a.out)
    print(f"{r['prediction']} (probability {r['probability']:.3f}); Grad-CAM saved to {a.out}")
