"""Shared definitions for the ACDC cardiac MRI classifier: classes, slice extraction, model and Grad-CAM."""

from pathlib import Path

import nibabel as nib
import numpy as np
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

# ACDC diagnostic groups: normal, previous myocardial infarction, dilated cardiomyopathy,
# hypertrophic cardiomyopathy, abnormal right ventricle
CLASS_NAMES = ["NOR", "MINF", "DCM", "HCM", "RV"]
ARCH = "resnet18"
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
WEIGHTS_PATH = OUTPUT_DIR / "best_model.pth"
NIFTI_SUFFIXES = (".nii", ".nii.gz")


def is_nifti(path) -> bool:
    return str(path).lower().endswith(NIFTI_SUFFIXES)


def build_model(pretrained: bool = True) -> torch.nn.Module:
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=len(CLASS_NAMES))


def slice_to_image(arr: np.ndarray) -> Image.Image:
    """2D MRI slice -> 8-bit RGB image: clip to the 1st-99th intensity percentile, scale to 0-255, rotate 90 deg."""
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    scaled = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return Image.fromarray(np.rot90(scaled).astype(np.uint8)).convert("RGB")


def middle_slice(volume_path):
    """Middle short-axis slice of a 3D volume (one cardiac phase). Returns (image, slice_index, n_slices)."""
    data = np.asanyarray(nib.load(str(volume_path)).dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume (one phase), got shape {data.shape}. Give the ED frame, not the 4D file.")
    index = data.shape[2] // 2
    return slice_to_image(data[:, :, index]), index, int(data.shape[2])


def load_input(path) -> Image.Image:
    """A NIfTI ED volume (its middle slice is used) or an already extracted 2D image."""
    if is_nifti(path):
        return middle_slice(path)[0]
    with Image.open(path) as img:
        return img.convert("RGB")


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def make_gradcam(model: torch.nn.Module, image: Image.Image, target_index: int, return_cam: bool = False):
    """Grad-CAM overlay (IMAGE_SIZE x IMAGE_SIZE) on ResNet-18 layer4, via pytorch-grad-cam."""
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():  # gradients must reach the target layer
        p.requires_grad_(True)
    rgb = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_index)])[0]
    overlay = Image.fromarray(show_cam_on_image(rgb, heatmap, use_rgb=True))
    return (overlay, heatmap) if return_cam else overlay  # heatmap: float array in [0, 1]
