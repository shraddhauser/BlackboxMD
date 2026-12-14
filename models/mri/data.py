"""Reading the ACDC dataset: one middle short-axis end-diastole slice per patient."""

import random
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Dataset

try:
    from .common import CLASS_NAMES, middle_slice
except ImportError:
    from common import CLASS_NAMES, middle_slice


def parse_info(cfg_path: Path) -> dict:
    """Info.cfg lines like 'ED: 1', 'Group: DCM'."""
    info = {}
    for line in Path(cfg_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return info


def find_ed_volume(patient_dir: Path, pid: str, ed: int):
    for suffix in (".nii.gz", ".nii"):
        p = patient_dir / f"{pid}_frame{ed:02d}{suffix}"
        if p.is_file():
            return p
    return None


def find_patients(root):
    """Every patient folder with an Info.cfg, a known group and an ED volume (duplicates in nested copies skipped)."""
    patients, seen, skipped = [], set(), []
    for cfg in sorted(Path(root).rglob("Info.cfg")):
        if "__MACOSX" in cfg.parts:
            continue
        pdir = cfg.parent
        pid = pdir.name
        if pid in seen:
            continue
        info = parse_info(cfg)
        group = info.get("Group")
        try:
            ed = int(float(info["ED"]))
        except (KeyError, ValueError):
            skipped.append((pid, "no ED frame in Info.cfg"))
            continue
        ed_path = find_ed_volume(pdir, pid, ed)
        if group not in CLASS_NAMES or ed_path is None:
            skipped.append((pid, "unknown group" if group not in CLASS_NAMES else "ED volume missing"))
            continue
        lower = [p.lower() for p in pdir.parts]
        split = "test" if any("test" in p for p in lower) else "train" if any("train" in p for p in lower) else None
        seen.add(pid)
        patients.append({"id": pid, "group": group, "label": CLASS_NAMES.index(group), "ed_frame": ed,
                         "ed_path": ed_path, "folder_split": split})
    return patients, skipped


def stratified_split(patients, fraction, seed):
    """Hold out `fraction` of the patients of each class."""
    by_label = defaultdict(list)
    for p in patients:
        by_label[p["label"]].append(p)
    rng = random.Random(seed)
    keep, held = [], []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda p: p["id"])
        rng.shuffle(group)
        n = max(1, round(len(group) * fraction))
        held += group[:n]
        keep += group[n:]
    return keep, held


def load_slices(patients):
    """Adds image, slice_index and n_slices to each patient record (images are small, so all are kept in memory)."""
    for p in patients:
        p["image"], p["slice_index"], p["n_slices"] = middle_slice(p["ed_path"])
    return patients


class SliceDataset(Dataset):
    def __init__(self, patients, transform):
        self.patients = list(patients)
        self.transform = transform

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, i):
        p = self.patients[i]
        return self.transform(p["image"]), p["label"]
