"""Build the grouped 5-fold cross-validation folds from data_splits/groups_v3.csv.

Outer folds: StratifiedGroupKFold on group_id (seed 42). For each fold, a validation split is
carved out of the remaining groups with a second StratifiedGroupKFold (1/5 of them, seed 42),
so train, val and test never share a group.

The folds are written to data_splits/folds_v3.csv and committed, so that Colab and a laptop use
identical folds whatever their scikit-learn versions. Columns: filepath, md5, label, group_id,
fold_0 ... fold_4 (each "train", "val" or "test").

Usage:
    python scripts/build_cv_folds.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
GROUPS_CSV = REPO_ROOT / "data_splits" / "groups_v3.csv"
FOLDS_CSV = REPO_ROOT / "data_splits" / "folds_v3.csv"
N_FOLDS = 5
VAL_PARTS = 5
SEED = 42


def make_folds(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Return an array [N, N_FOLDS] of "train" / "val" / "test"."""
    roles = np.full((len(labels), N_FOLDS), "train", dtype=object)
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (rest, test) in enumerate(outer.split(labels, labels, groups)):
        roles[test, k] = "test"
        inner = StratifiedGroupKFold(n_splits=VAL_PARTS, shuffle=True, random_state=SEED)
        _, val = next(inner.split(labels[rest], labels[rest], groups[rest]))
        roles[rest[val], k] = "val"
    return roles


def main() -> int:
    with open(GROUPS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    roles = make_folds(labels, groups)

    with open(FOLDS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filepath", "md5", "label", "group_id"] + [f"fold_{k}" for k in range(N_FOLDS)])
        for r, role in zip(rows, roles):
            w.writerow([r["filepath"], r["md5"], r["label"], r["group_id"], *role])

    classes = sorted(set(labels))
    print(f"{'fold':<6}{'split':<7}{'images':>7}{'groups':>8}  " + "  ".join(classes))
    for k in range(N_FOLDS):
        for split in ("train", "val", "test"):
            m = roles[:, k] == split
            c = Counter(labels[m])
            print(f"{k:<6}{split:<7}{m.sum():>7}{len(set(groups[m])):>8}  "
                  + "  ".join(f"{c[x]:>{len(x)}}" for x in classes))
    print(f"Wrote {FOLDS_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
