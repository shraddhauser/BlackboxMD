"""Reading the Kaggle "chest-xray-pneumonia" folders and splitting them by patient."""

import random
import re
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Dataset

try:
    from .common import CLASS_NAMES, load_rgb
except ImportError:
    from common import CLASS_NAMES, load_rgb

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}


def find_data_root(base) -> Path:
    """Return the folder that holds train/ and test/ (the zip nests chest_xray/ and adds __MACOSX/)."""
    base = Path(base)
    candidates = [
        p for p in [base, *base.rglob("*")]
        if p.is_dir() and "__MACOSX" not in p.parts and (p / "train").is_dir() and (p / "test").is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(f"No folder with train/ and test/ found under {base}")
    return min(candidates, key=lambda p: len(p.parts))


def list_split(root: Path, split: str):
    """(path, label) pairs for one dataset split; empty if the split folder is missing."""
    items = []
    for label, cls in enumerate(CLASS_NAMES):
        folder = root / split / cls
        if not folder.is_dir():
            continue
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS and not f.name.startswith("."):
                items.append((f, label))
    return items


def patient_id(path: Path) -> str:
    """Patient key from the file name: person123_bacteria_45 -> person123, IM-0115-0001 -> IM-0115."""
    name = Path(path).stem
    m = re.match(r"(person\d+)_", name)
    if m:
        return m.group(1)
    m = re.match(r"((?:NORMAL2-)?IM-\d+)", name)
    if m:
        return m.group(1)
    return name


def group_split(items, val_fraction=0.1, seed=42):
    """Split into train/val so that no patient is in both; done per class to keep the class ratio."""
    groups = defaultdict(list)
    for item in items:
        groups[patient_id(item[0])].append(item)
    by_label = defaultdict(list)
    for key in sorted(groups):
        by_label[groups[key][0][1]].append(key)
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(by_label):
        keys = by_label[label]
        rng.shuffle(keys)
        n_val = max(1, round(len(keys) * val_fraction))
        for k in keys[:n_val]:
            val.extend(groups[k])
        for k in keys[n_val:]:
            train.extend(groups[k])
    return train, val


class XrayDataset(Dataset):
    def __init__(self, items, transform):
        self.items = list(items)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(load_rgb(path)), label
