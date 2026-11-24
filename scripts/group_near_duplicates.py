"""Group near-duplicate images so that a whole group can be kept on one side of a split.

Two detectors are run on every pair of unique images listed in data_splits/split_v2.csv:
  * pHash (64-bit, DCT based): match if Hamming distance <= 8
  * ImageNet DenseNet-121 embedding: match if cosine similarity >= 0.95
Matching pairs are connected with union-find; each connected component is one group.

--match chooses how the detectors combine:
  combined  cosine >= 0.95, or (pHash <= 8 and cosine >= 0.93) (default)
  or     either detector matches
  and    both detectors must match
  cos    embedding only
  phash  pHash only

"combined" was chosen over "or" because "or" chains 464 of the 846 images into one group. The choice
used pair labels and the saved image sheets only, never model accuracy.

Groups approximate "same scan / same patient". The dataset has no patient IDs, so this can be
neither complete nor exact. The image with two conflicting labels is not in split_v2.csv and is
therefore not in the output either.

Outputs (folders can be changed with --csv-out / --image-dir):
  data_splits/groups_v3.csv               filepath, md5, label, group_id
  docs/images/near_dup_examples.png       30 matched pairs
  docs/images/near_dup_borderline.png     30 pairs just under the thresholds (not matched)

Usage:
    python scripts/group_near_duplicates.py
    python scripts/group_near_duplicates.py --match or
"""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.fft import dctn
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml_common import REPO_ROOT, SPLIT_CSV, eval_transform, get_device  # noqa: E402

SEED = 42
N_PAIRS = 30
THUMB = 200
CAPTION = 44


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)  # root is the smallest index, so ids are deterministic


def phash(image: Image.Image) -> np.ndarray:
    """64-bit DCT perceptual hash as a boolean vector."""
    gray = np.asarray(image.convert("L").resize((32, 32), Image.LANCZOS), dtype=float)
    low = dctn(gray, norm="ortho")[:8, :8].ravel()
    return low > np.median(low)


def load_rows():
    with open(SPLIT_CSV, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filepath"])
    for r in rows:
        if hashlib.md5((REPO_ROOT / r["filepath"]).read_bytes()).hexdigest() != r["md5"]:
            raise RuntimeError(f"MD5 mismatch: {r['filepath']} (see scripts/download_data.md)")
    return rows


@torch.no_grad()
def compute_features(rows, batch_size: int = 32):
    """Return (hashes [N, 64] bool, L2-normalised embeddings [N, 1024])."""
    device = get_device()
    net = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    net.classifier = torch.nn.Identity()
    net.to(device).eval()
    hashes, embeddings = [], []
    for start in range(0, len(rows), batch_size):
        tensors = []
        for r in rows[start:start + batch_size]:
            image = Image.open(REPO_ROOT / r["filepath"])
            hashes.append(phash(image))
            tensors.append(eval_transform(image.convert("RGB")))
        embeddings.append(net(torch.stack(tensors).to(device)).cpu().numpy())
    emb = np.concatenate(embeddings)
    return np.array(hashes), emb / np.linalg.norm(emb, axis=1, keepdims=True)


def match_matrix(ham, cos, mode: str, args) -> np.ndarray:
    p, c = ham <= args.hamming, cos >= args.cosine
    return {
        "combined": c | (p & (cos >= args.phash_min_cosine)),
        "or": p | c,
        "and": p & c,
        "cos": c,
        "phash": p,
    }[mode]


def group_images(matches: np.ndarray):
    """Union-find over matching pairs; returns a group number per image, numbered by first appearance."""
    uf = UnionFind(len(matches))
    for i, j in zip(*np.where(np.triu(matches, 1))):
        uf.union(int(i), int(j))
    numbering = {}
    return [numbering.setdefault(uf.find(i), len(numbering)) for i in range(len(matches))]


def summary(groups, labels, matches):
    sizes = Counter(groups)
    labels_in = defaultdict(set)
    for g, lbl in zip(groups, labels):
        labels_in[g].add(lbl)
    cross = int((np.triu(matches, 1) & (labels[:, None] != labels[None])).sum())
    return {
        "pairs": int(np.triu(matches, 1).sum()),
        "cross": cross,
        "groups": len(sizes),
        "singletons": sum(1 for s in sizes.values() if s == 1),
        "largest": max(sizes.values()),
        "mixed": sum(1 for s in labels_in.values() if len(s) > 1),
        "sizes": sizes,
    }


def pick(candidates, n, used_images):
    """First n pairs from candidates, using each image at most once per sheet."""
    chosen = []
    for i, j in candidates:
        if len(chosen) == n:
            break
        if i not in used_images and j not in used_images:
            used_images.update((i, j))
            chosen.append((i, j))
    return chosen


def draw_sheet(pairs, rows, ham, cos, groups, title, out_path: Path, per_row: int = 3):
    gap = 14
    cell_w, cell_h = 2 * THUMB + gap, THUMB + CAPTION + gap
    n_rows = -(-len(pairs) // per_row)
    sheet = Image.new("RGB", (per_row * cell_w + gap, n_rows * cell_h + 40), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 12), title, fill="black")
    for k, (i, j, kind) in enumerate(pairs):
        x, y = gap + (k % per_row) * cell_w, 40 + (k // per_row) * cell_h
        for offset, idx in ((0, i), (THUMB, j)):
            thumb = Image.open(REPO_ROOT / rows[idx]["filepath"]).convert("RGB").resize((THUMB, THUMB))
            sheet.paste(thumb, (x + offset, y))
        same = rows[i]["label"] == rows[j]["label"]
        label = rows[i]["label"] if same else f"{rows[i]['label']} / {rows[j]['label']}"
        draw.text((x, y + THUMB + 2), f"#{k + 1} {kind}: hamming={ham[i, j]} cosine={cos[i, j]:.3f}"
                  f" | {'same' if groups[i] == groups[j] else 'different'} group", fill="black")
        draw.text((x, y + THUMB + 15), ("" if same else "LABELS DIFFER: ") + label, fill="black" if same else "red")
        names = " | ".join(Path(rows[n]["filepath"]).name[:30] for n in (i, j))
        draw.text((x, y + THUMB + 28), names, fill="gray")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)


def example_pairs(matches, ham, cos, args, rng):
    """30 matched pairs: up to 10 per kind, hardest (closest to the threshold) where only one detector fires."""
    idx = [(int(i), int(j)) for i, j in zip(*np.where(np.triu(matches, 1)))]
    rng.shuffle(idx)
    p = {(i, j): ham[i, j] <= args.hamming for i, j in idx}
    c = {(i, j): cos[i, j] >= args.cosine for i, j in idx}
    kinds = {
        "both": [q for q in idx if p[q] and c[q]],
        "pHash only": sorted((q for q in idx if p[q] and not c[q]), key=lambda q: -ham[q]),
        "cosine only": sorted((q for q in idx if c[q] and not p[q]), key=lambda q: cos[q]),
    }
    used, out = set(), []
    for kind in ("cosine only", "pHash only", "both"):
        out += [(i, j, kind) for i, j in pick(kinds[kind], 10, used)]
    if len(out) < N_PAIRS:
        for kind, cand in kinds.items():
            out += [(i, j, kind) for i, j in pick(cand, N_PAIRS - len(out), used)]
    return out


def borderline_pairs(matches, ham, cos, args, rng):
    """30 unmatched pairs: 15 with the highest cosine, 15 near the pHash rule.

    For "combined", near the pHash rule means Hamming within the limit but cosine just too low.
    """
    idx = [(int(i), int(j)) for i, j in zip(*np.where(np.triu(~matches, 1)))]
    rng.shuffle(idx)
    used = set()
    by_cos = pick(sorted(idx, key=lambda q: -cos[q]), N_PAIRS // 2, used)
    if args.match == "combined":
        ordered = sorted((q for q in idx if ham[q] <= args.hamming), key=lambda q: -cos[q])
    else:
        ordered = sorted(idx, key=lambda q: ham[q])
    by_ham = pick(ordered, N_PAIRS - N_PAIRS // 2, used)
    return [(i, j, "near cosine") for i, j in by_cos] + [(i, j, "near pHash") for i, j in by_ham]


def main() -> int:
    parser = argparse.ArgumentParser(description="Group near-duplicate images into data_splits/groups_v3.csv")
    parser.add_argument("--hamming", type=int, default=8, help="max pHash Hamming distance for a match")
    parser.add_argument("--cosine", type=float, default=0.95, help="min embedding cosine for a match")
    parser.add_argument("--match", choices=["combined", "or", "and", "cos", "phash"], default="combined")
    parser.add_argument("--phash-min-cosine", type=float, default=0.93,
                        help="combined rule: min cosine for a pHash match to count")
    parser.add_argument("--csv-out", default=str(REPO_ROOT / "data_splits" / "groups_v3.csv"))
    parser.add_argument("--image-dir", default=str(REPO_ROOT / "docs" / "images"))
    args = parser.parse_args()

    rows = load_rows()
    labels = np.array([r["label"] for r in rows])
    hashes, emb = compute_features(rows)
    ham = (hashes[:, None] != hashes[None]).sum(axis=2)
    cos = emb @ emb.T

    print(f"Images: {len(rows)} | thresholds: hamming <= {args.hamming}, cosine >= {args.cosine}")
    print("\nHow the detectors combine (cross-label = matched pair whose two labels differ):")
    print(f"{'match':<10}{'pairs':>7}{'cross-label':>13}{'groups':>8}{'singletons':>12}{'largest':>9}{'mixed-label groups':>20}")
    for mode in ("combined", "or", "and", "cos", "phash"):
        m = match_matrix(ham, cos, mode, args)
        s = summary(group_images(m), labels, m)
        print(f"{mode:<10}{s['pairs']:>7}{s['cross']:>13}{s['groups']:>8}{s['singletons']:>12}{s['largest']:>9}{s['mixed']:>20}")

    matches = match_matrix(ham, cos, args.match, args)
    groups = group_images(matches)
    s = summary(groups, labels, matches)

    csv_out = Path(args.csv_out)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filepath", "md5", "label", "group_id"])
        w.writerows([r["filepath"], r["md5"], r["label"], f"g{g:04d}"] for r, g in zip(rows, groups))

    rng = np.random.default_rng(SEED)
    image_dir = Path(args.image_dir)
    rule = f"match={args.match}, hamming<={args.hamming}, cosine>={args.cosine}"
    if args.match == "combined":
        rule = f"cosine>={args.cosine}, or hamming<={args.hamming} with cosine>={args.phash_min_cosine}"
    draw_sheet(example_pairs(matches, ham, cos, args, rng), rows, ham, cos, groups,
               f"Matched pairs ({rule})", image_dir / "near_dup_examples.png")
    draw_sheet(borderline_pairs(matches, ham, cos, args, rng), rows, ham, cos, groups,
               f"NOT matched, closest to the thresholds ({rule})", image_dir / "near_dup_borderline.png")

    print(f"\n=== Saved grouping: match={args.match} ===")
    print(f"Groups: {s['groups']} | largest: {s['largest']} images ({s['largest'] / len(rows):.1%})"
          f" | groups with mixed labels: {s['mixed']}")
    print("Group size distribution (size: number of groups):")
    for size, n in sorted(Counter(s["sizes"].values()).items()):
        print(f"  {size:>4}: {n}")
    print("Groups containing each label: "
          + ", ".join(f"{lbl}={len({g for g, x in zip(groups, labels) if x == lbl})}" for lbl in sorted(set(labels))))
    print(f"Wrote {csv_out}, {image_dir / 'near_dup_examples.png'}, {image_dir / 'near_dup_borderline.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
