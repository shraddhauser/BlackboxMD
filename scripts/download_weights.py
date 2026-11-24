"""Download model weights into models/ and verify their SHA256.

Usage:
    python scripts/download_weights.py            # download all known weights
    python scripts/download_weights.py --force    # re-download even if the file exists
    python scripts/download_weights.py best_densenet121.pth    # only the named file(s)

The weights are hosted as assets on the GitHub Releases ``v1.0-weights`` and ``v2.0-weights`` of
shraddhauser/BlackboxMD. They are not committed to git (models/*.pth is gitignored).
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RELEASES_URL = "https://github.com/shraddhauser/BlackboxMD/releases/download"

# filename -> (release tag, expected SHA256 of the file)
WEIGHTS = {
    "best_densenet121.pth": ("v1.0-weights", "84425ed082ec0ec174e38a286376feb81609b7a4d247e62e7a7a0da0704f1250"),
    "densenet121_v2.pth": ("v2.0-weights", "68ff4b756801955eb2c7311f7f249002911d458f5f5301134ea7718e281da208"),
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(filename: str, tag: str, expected_sha: str, force: bool = False) -> bool:
    target = MODELS_DIR / filename
    if target.exists() and not force:
        if sha256_of(target) == expected_sha:
            print(f"[ok] {filename} already present, SHA256 verified")
            return True
        print(f"[!] {filename} exists but its SHA256 does not match; re-downloading")

    url = f"{RELEASES_URL}/{tag}/{filename}"
    tmp = target.with_suffix(target.suffix + ".part")
    print(f"[..] downloading {url}")
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as e:
        print(f"[x] download failed for {filename}: {e}")
        tmp.unlink(missing_ok=True)
        return False

    actual = sha256_of(tmp)
    if actual != expected_sha:
        print(f"[x] SHA256 mismatch for {filename}: expected {expected_sha}, got {actual}")
        tmp.unlink(missing_ok=True)
        return False

    tmp.replace(target)
    print(f"[ok] saved {target.relative_to(REPO_ROOT)} (SHA256 verified)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="FILE", help=f"default: all of {', '.join(WEIGHTS)}")
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = parser.parse_args()

    unknown = [n for n in args.names if n not in WEIGHTS]
    if unknown:
        parser.error(f"unknown weights: {', '.join(unknown)}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = [download(name, tag, sha, args.force) for name, (tag, sha) in WEIGHTS.items()
               if not args.names or name in args.names]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
