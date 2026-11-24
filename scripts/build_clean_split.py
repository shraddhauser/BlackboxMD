"""Build a hash-deduplicated train/val/test split.

1. Hash every image under Data/ (MD5 of the file bytes).
2. Group byte-identical files and keep one copy per hash.
3. Stratified split of the unique hashes: 70/15/15 train/val/test, seed 42.
4. Write data_splits/split_v2.csv with columns: filepath, md5, label, split.

Usage:
    python scripts/build_clean_split.py            # build the split (overwrites the CSV)
    python scripts/build_clean_split.py --verify   # check Data/ against the committed CSV

The committed CSV shows that no byte-identical file appears in more than one split. It does not
rule out near-duplicates (re-encoded copies) or different slices of the same patient: the dataset
has no patient IDs, so this is an image-level split, not a patient-level one.
"""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "Data"
SPLIT_CSV = REPO_ROOT / "data_splits" / "split_v2.csv"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASSES = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]
SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def label_from_folder(folder_name: str) -> str:
    """Map a Kaggle class folder name (possibly with a TNM suffix) to a canonical class."""
    lower = folder_name.lower()
    for keyword, label in (("adeno", CLASSES[0]), ("large", CLASSES[1]),
                           ("normal", CLASSES[2]), ("squamous", CLASSES[3])):
        if keyword in lower:
            return label
    raise ValueError(f"Unknown class directory name: {folder_name}")


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def build() -> int:
    if not DATA_ROOT.exists():
        print(f"[x] {DATA_ROOT} not found. See scripts/download_data.md")
        return 1

    files = list_images(DATA_ROOT)
    by_hash = defaultdict(list)  # md5 -> [(relative posix path, label)]
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        by_hash[md5_of(p)].append((rel, label_from_folder(p.parent.name)))

    # Original-split overlap (for the record; the old split folders are ignored from here on)
    orig_split_hashes = defaultdict(set)
    for h, items in by_hash.items():
        for rel, _ in items:
            orig_split_hashes[rel.split("/")[1]].add(h)
    train_like = orig_split_hashes.get("train", set()) | orig_split_hashes.get("valid", set())
    test_files_leaked = sum(
        1 for h, items in by_hash.items() for rel, _ in items
        if rel.split("/")[1] == "test" and h in train_like
    )
    n_test_files = sum(1 for p in files if p.relative_to(DATA_ROOT).parts[0] == "test")

    # Identical bytes with different labels cannot be resolved automatically: drop and report them.
    conflicts = {h: items for h, items in by_hash.items() if len({lbl for _, lbl in items}) > 1}
    unique = {h: items for h, items in by_hash.items() if h not in conflicts}

    hashes = sorted(unique)
    labels = [unique[h][0][1] for h in hashes]
    representative = {h: sorted(unique[h])[0][0] for h in hashes}  # deterministic: first path

    val_test_frac = RATIOS["val"] + RATIOS["test"]
    train_h, rest_h, _, rest_y = train_test_split(
        hashes, labels, test_size=val_test_frac, stratify=labels, random_state=SEED)
    val_h, test_h = train_test_split(
        rest_h, test_size=RATIOS["test"] / val_test_frac, stratify=rest_y, random_state=SEED)
    split_of = {**{h: "train" for h in train_h}, **{h: "val" for h in val_h}, **{h: "test" for h in test_h}}

    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(((representative[h], h, unique[h][0][1], split_of[h]) for h in hashes),
                  key=lambda r: (r[3], r[2], r[0]))
    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filepath", "md5", "label", "split"])
        w.writerows(rows)

    print("=== Duplicate audit (original Data/ folders) ===")
    print(f"Image files found:              {len(files)}")
    print(f"Unique images (by MD5):         {len(by_hash)}")
    print(f"Redundant duplicate copies:     {len(files) - len(by_hash)}")
    print(f"Hashes with >1 copy:            {sum(1 for v in by_hash.values() if len(v) > 1)}")
    print(f"Original test files also in train/valid: {test_files_leaked} of {n_test_files}")
    print(f"Hashes with conflicting labels (dropped): {len(conflicts)}")
    for h, items in conflicts.items():
        print(f"    {h}: {items}")
    print()
    print(f"=== split_v2 (seed {SEED}, stratified by label) -> {SPLIT_CSV.relative_to(REPO_ROOT).as_posix()} ===")
    counts = Counter((r[3], r[2]) for r in rows)
    header = f"{'split':<6}" + "".join(f"{c:>26}" for c in CLASSES) + f"{'total':>8}{'share':>8}"
    print(header)
    for s in RATIOS:
        tot = sum(counts[(s, c)] for c in CLASSES)
        print(f"{s:<6}" + "".join(f"{counts[(s, c)]:>26}" for c in CLASSES)
              + f"{tot:>8}{tot / len(rows):>8.1%}")
    print(f"{'total':<6}" + "".join(f"{sum(counts[(s, c)] for s in RATIOS):>26}" for c in CLASSES)
          + f"{len(rows):>8}")
    return 0


def verify() -> int:
    """Check that Data/ matches the committed CSV: files exist, hashes match, no cross-split MD5."""
    if not SPLIT_CSV.exists():
        print(f"[x] {SPLIT_CSV} not found")
        return 1
    with open(SPLIT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    problems = 0
    splits_per_hash = defaultdict(set)
    for r in rows:
        splits_per_hash[r["md5"]].add(r["split"])
        p = REPO_ROOT / r["filepath"]
        if not p.exists():
            print(f"[x] missing: {r['filepath']}")
            problems += 1
        elif md5_of(p) != r["md5"]:
            print(f"[x] MD5 mismatch: {r['filepath']}")
            problems += 1
    leaked = [h for h, s in splits_per_hash.items() if len(s) > 1]
    if leaked:
        print(f"[x] {len(leaked)} MD5s appear in more than one split")
        problems += len(leaked)
    print(f"Checked {len(rows)} rows: {Counter(r['split'] for r in rows)}")
    print("[ok] split_v2.csv matches Data/" if problems == 0 else f"[x] {problems} problem(s)")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or verify data_splits/split_v2.csv")
    parser.add_argument("--verify", action="store_true", help="verify Data/ against the existing CSV")
    args = parser.parse_args()
    sys.exit(verify() if args.verify else build())
