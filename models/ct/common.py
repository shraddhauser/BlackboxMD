"""Lung CT classifier from BlackboxMD: model definition, preprocessing, weights and Grad-CAM.

Same architecture and preprocessing as BlackboxMD (github.com/shraddhauser/BlackboxMD, ml_common.py):
torchvision DenseNet-121 with a Dropout(0.2) + Linear head, 4 classes, 256x256 RGB input, ImageNet normalisation.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms

CLASS_NAMES = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]
IMAGE_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = HERE / "weights" / "densenet121_v2.pth"
CALIBRATION_PATH = HERE / "calibration.json"
WEIGHTS_URL = "https://github.com/shraddhauser/BlackboxMD/releases/download/v2.0-weights/densenet121_v2.pth"
WEIGHTS_SHA256 = "68ff4b756801955eb2c7311f7f249002911d458f5f5301134ea7718e281da208"


def build_model(num_classes: int = len(CLASS_NAMES)) -> nn.Module:
    model = models.densenet121(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(model.classifier.in_features, num_classes))
    return model


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_rgb(path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_weights(dest=WEIGHTS_PATH) -> Path:
    """Download the v2 checkpoint from the BlackboxMD GitHub release and check its SHA256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    if sha256_of(tmp) != WEIGHTS_SHA256:
        tmp.unlink()
        raise RuntimeError("Downloaded weights failed the SHA256 check")
    tmp.replace(dest)
    return dest


def get_temperature(weights_path: Path) -> float:
    """Temperature from calibration.json if it was fitted for this checkpoint, otherwise 1.0 (plain softmax)."""
    try:
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        if data.get("checkpoint") != Path(weights_path).name:
            return 1.0
        t = float(data["temperature"])
        return t if t > 0 else 1.0
    except (OSError, ValueError, KeyError, TypeError):
        return 1.0


def make_gradcam(model: nn.Module, image: Image.Image, target_index: int, return_cam: bool = False):
    """Grad-CAM overlay (IMAGE_SIZE x IMAGE_SIZE) on the last dense block, as in BlackboxMD, via pytorch-grad-cam."""
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():  # gradients must reach the target layer
        p.requires_grad_(True)
    rgb = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with GradCAM(model=model, target_layers=[model.features.denseblock4]) as cam:
        heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_index)])[0]
    overlay = Image.fromarray(show_cam_on_image(rgb, heatmap, use_rgb=True))
    return (overlay, heatmap) if return_cam else overlay  # heatmap: float array in [0, 1]
