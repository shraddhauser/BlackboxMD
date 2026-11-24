"""Shared pieces for train.py, evaluate.py and scripts/fit_temperature.py.

Keeping the dataset, transforms and model definition in one place guarantees that
training, calibration and evaluation all build exactly the same network.
"""

import csv
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parent
SPLIT_CSV = REPO_ROOT / "data_splits" / "split_v2.csv"
FOLDS_CSV = REPO_ROOT / "data_splits" / "folds_v3.csv"  # grouped 5-fold CV, see scripts/build_cv_folds.py
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

IMAGE_SIZE = 256
CANONICAL_CLASSES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]
_NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    _NORMALIZE,
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    _NORMALIZE,
])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cv_fold_columns(csv_path=FOLDS_CSV):
    """Names of the fold columns in folds_v3.csv: ["fold_0", ..., "fold_4"]."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [c for c in next(csv.reader(f)) if c.startswith("fold_")]


def check_cv_folds(n_folds: int) -> None:
    available = len(cv_fold_columns())
    if n_folds != available:
        raise SystemExit(f"--cv {n_folds} requested, but {FOLDS_CSV.name} defines {available} folds")


def fold_checkpoint_path(fold: int, models_dir=MODELS_DIR) -> Path:
    return Path(models_dir) / f"densenet121_v3_fold{fold}.pth"


def text_sha256(path) -> str:
    """SHA256 of a text file, ignoring Windows/Unix line-ending differences."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class SplitCSVDataset(Dataset):
    """Images listed in a split CSV for one split ("train", "val" or "test").

    Defaults to split_v2.csv. For cross-validation pass csv_path=FOLDS_CSV and split_column="fold_0" etc.
    """

    def __init__(self, split: str, csv_path=SPLIT_CSV, transform=None, root=REPO_ROOT, split_column="split"):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.transform = transform
        self.samples = []
        self.filepaths = []  # repo-relative, same order as samples
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row[split_column] == split:
                    label = CANONICAL_CLASSES.index(row["label"])
                    self.samples.append((os.path.join(root, row["filepath"]), label))
                    self.filepaths.append(row["filepath"])
        if not self.samples:
            raise RuntimeError(f"No rows for split '{split}' in {csv_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_model(num_classes: int = len(CANONICAL_CLASSES), pretrained: bool = False) -> nn.Module:
    """DenseNet-121 with the Dropout + Linear head used since v1 (train.py)."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(model.classifier.in_features, num_classes),
    )
    return model


def load_checkpoint(path, device):
    """Load a checkpoint saved by train.py and return (model in eval mode, class_names, checkpoint)."""
    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint.get("class_names", CANONICAL_CLASSES)
    model = build_model(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, class_names, checkpoint


@torch.no_grad()
def collect_logits(model, loader, device):
    """Run the model over a loader and return (logits [N, C], labels [N]) as CPU tensors."""
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        all_logits.append(model(images.to(device)).cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)
