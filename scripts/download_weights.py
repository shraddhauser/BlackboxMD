"""Download the trained weights of the multimodal branch from the GitHub release and check each SHA-256.

    python scripts/download_weights.py            # only the files that are missing
    python scripts/download_weights.py --force    # download all again

The CT v2 checkpoint is downloaded separately by models/ct/infer.py --download-weights (BlackboxMD release v2.0).
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "https://github.com/shraddhauser/BlackboxMD/releases/download/multimodal-weights-v1/"
FILES = [  # (asset name, destination, sha256)
    ("xray_densenet121.pth", "models/xray/outputs/best_model.pth",
     "2f24a6b56f50a33f19d01e7b9d066f6a4b9cf583ad22b5b357502dcb2b2df8c5"),
    ("mri_resnet18.pth", "models/mri/outputs/best_model.pth",
     "0f3eda952ef37c82d254e9821c8c90087f82bb12461ad8079a4038573ef3dcd3"),
    ("ct_densenet121_v3.pth", "models/ct/weights/densenet121_v3.pth",
     "a02c877ba85435b8edcee470f5256e469fe4ea7b1bd8e0d519b234f9e27b8c98"),
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(asset: str, dest: Path, sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"downloading {asset} ...", flush=True)
    urllib.request.urlretrieve(RELEASE + asset, tmp)
    if sha256_of(tmp) != sha:
        tmp.unlink()
        raise RuntimeError(f"{asset} failed the SHA-256 check; not saved")
    tmp.replace(dest)
    print(f"  saved {dest} (SHA-256 checked)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--root", default=str(ROOT), help="project folder to save into (default: this checkout)")
    args = ap.parse_args()
    root = Path(args.root)
    failed = 0
    for asset, rel, sha in FILES:
        dest = root / rel
        if dest.is_file() and not args.force:
            continue
        try:
            fetch(asset, dest, sha)
        except Exception as e:  # keep going: one missing model only disables that modality
            print(f"  [warn] {asset}: {e}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
