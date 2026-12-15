"""Shared definitions for the chest X-ray classifier: classes, preprocessing, model and Grad-CAM."""

from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # folder names in the dataset
POSITIVE_INDEX = 1  # PNEUMONIA is the positive class for sensitivity/AUROC
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
WEIGHTS_PATH = OUTPUT_DIR / "best_model.pth"


def pick_architecture(cuda_available: bool) -> str:
    """DenseNet-121 on a GPU, ResNet-18 on a CPU."""
    return "densenet121" if cuda_available else "resnet18"


def build_model(arch: str, pretrained: bool = True) -> torch.nn.Module:
    return timm.create_model(arch, pretrained=pretrained, num_classes=len(CLASS_NAMES))


def set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the classifier head."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def gradcam_target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch.startswith("densenet"):
        return model.features.norm5
    raise ValueError(f"No Grad-CAM layer defined for {arch}")


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_rgb(path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def make_gradcam(model: torch.nn.Module, arch: str, image: Image.Image, target_index: int, return_cam: bool = False):
    """Grad-CAM overlay (IMAGE_SIZE x IMAGE_SIZE) for one image and one class, using pytorch-grad-cam."""
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():  # gradients must reach the target layer
        p.requires_grad_(True)
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with GradCAM(model=model, target_layers=[gradcam_target_layer(model, arch)]) as cam:
        heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_index)])[0]
    overlay = Image.fromarray(show_cam_on_image(rgb, heatmap, use_rgb=True))
    return (overlay, heatmap) if return_cam else overlay  # heatmap: float array in [0, 1]
