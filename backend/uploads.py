"""Checks on uploaded files. The type is decided from the content, never from the client's file name."""

import gzip
import io
import tempfile
from pathlib import Path

from PIL import Image

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_NIFTI_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_NIFTI_UNCOMPRESSED = 300 * 1024 * 1024

ALLOWED = {
    "XRAY": {".png", ".jpg"},
    "CT": {".png", ".jpg"},
    "MRI": {".png", ".jpg", ".nii", ".nii.gz"},
}


class UploadError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _sniff(content: bytes) -> str:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if content.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if content.startswith(b"\x1f\x8b"):
        return ".nii.gz"
    if len(content) >= 348 and content[344:348] in (b"n+1\x00", b"ni1\x00"):
        return ".nii"
    return ""


def _check_image(content: bytes) -> None:
    try:
        with Image.open(io.BytesIO(content)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise UploadError(413, "The image has more than 16 megapixels")
            img.verify()
        with Image.open(io.BytesIO(content)) as img:
            img.load()
    except UploadError:
        raise
    except Exception:
        raise UploadError(400, "The file is not a readable image") from None


def _check_nifti(content: bytes, suffix: str) -> None:
    import nibabel as nib

    if suffix == ".nii.gz":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(content)) as gz:
                raw = gz.read(MAX_NIFTI_UNCOMPRESSED + 1)
        except OSError:
            raise UploadError(400, "The file is not a readable NIfTI volume") from None
        if len(raw) > MAX_NIFTI_UNCOMPRESSED:
            raise UploadError(413, "The NIfTI volume is too large when uncompressed")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"volume{suffix}"
        path.write_bytes(content)
        try:
            shape = nib.load(str(path)).shape
        except Exception:
            raise UploadError(400, "The file is not a readable NIfTI volume") from None
    if not (len(shape) == 3 or (len(shape) == 4 and shape[3] == 1)):
        raise UploadError(400, f"Expected one 3D volume (the end-diastole frame), got shape {list(shape)}")


def validate_upload(content: bytes, modality: str) -> str:
    """Return the file suffix to store the upload with, or raise UploadError."""
    if not content:
        raise UploadError(400, "The file is empty")
    suffix = _sniff(content)
    if suffix not in ALLOWED[modality]:
        allowed = ", ".join(sorted(ALLOWED[modality]))
        raise UploadError(415, f"{modality} accepts {allowed} files")
    limit = MAX_NIFTI_BYTES if suffix.startswith(".nii") else MAX_IMAGE_BYTES
    if len(content) > limit:
        raise UploadError(413, f"The file is larger than {limit // (1024 * 1024)} MB")
    if suffix.startswith(".nii"):
        _check_nifti(content, suffix)
    else:
        _check_image(content)
    return suffix
