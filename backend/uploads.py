"""Checks on uploaded files. The type is decided from the content, never from the client's file name.

DICOM files are converted to an 8-bit PNG here and only the PNG is stored, so the DICOM header (which can hold
patient names, IDs and dates) is never written to disk. Ultrasound clips (MP4/WebM) are only checked by container
type and size; no ultrasound model exists yet.
"""

import gzip
import io
import tempfile
from pathlib import Path

from PIL import Image

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_NIFTI_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_NIFTI_UNCOMPRESSED = 300 * 1024 * 1024
MAX_DICOM_BYTES = 50 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_BYTES = max(MAX_IMAGE_BYTES, MAX_NIFTI_BYTES, MAX_DICOM_BYTES, MAX_VIDEO_BYTES)

ALLOWED = {
    "XRAY": {".png", ".jpg", ".dcm"},
    "CT": {".png", ".jpg", ".dcm"},
    "MRI": {".png", ".jpg", ".dcm", ".nii", ".nii.gz"},
    "ULTRASOUND": {".mp4", ".webm"},
}
LIMITS = {".nii": MAX_NIFTI_BYTES, ".nii.gz": MAX_NIFTI_BYTES, ".dcm": MAX_DICOM_BYTES, ".mp4": MAX_VIDEO_BYTES,
          ".webm": MAX_VIDEO_BYTES}
# DICOM Modality tag -> our modality; a clear mismatch with the chosen modality is refused
DICOM_MODALITY = {"CT": "CT", "CR": "XRAY", "DX": "XRAY", "DR": "XRAY", "MR": "MRI", "US": "ULTRASOUND"}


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
    if len(content) >= 132 and content[128:132] == b"DICM":
        return ".dcm"
    if len(content) >= 12 and content[4:8] == b"ftyp":
        return ".mp4"
    if content.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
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


def _first(value):
    try:
        return float(value[0] if hasattr(value, "__len__") and not isinstance(value, str) else value)
    except (TypeError, ValueError, IndexError):
        return None


def dicom_to_png(content: bytes, modality: str) -> tuple:
    """Convert a single-frame DICOM image to an 8-bit PNG. Returns (png_bytes, info); the header is not kept."""
    import numpy as np
    import pydicom

    try:
        ds = pydicom.dcmread(io.BytesIO(content))
    except Exception:
        raise UploadError(400, "The file is not a readable DICOM file") from None
    tag = str(ds.get("Modality", "") or "").upper()
    if tag in DICOM_MODALITY and DICOM_MODALITY[tag] != modality:
        raise UploadError(400, f"The DICOM file says its modality is {tag}, but {modality} was chosen")
    if "PixelData" not in ds:
        raise UploadError(400, "The DICOM file has no image")
    try:
        arr = ds.pixel_array
    except Exception:
        raise UploadError(415, "This DICOM file uses a compression that is not supported here; export it as PNG")
    samples = int(ds.get("SamplesPerPixel", 1) or 1)
    if (samples == 1 and arr.ndim != 2) or (samples == 3 and arr.ndim != 3):
        raise UploadError(400, "Multi-frame DICOM is not supported; upload a single image")
    if arr.shape[0] * arr.shape[1] > MAX_PIXELS:
        raise UploadError(413, "The image has more than 16 megapixels")
    window = "colour image, used as stored"
    if samples == 1:
        arr = arr.astype(np.float64) * float(ds.get("RescaleSlope", 1) or 1) + float(ds.get("RescaleIntercept", 0) or 0)
        centre, width = _first(ds.get("WindowCenter")), _first(ds.get("WindowWidth"))
        if centre is not None and width and width > 1:
            low, high = centre - width / 2, centre + width / 2
            window = f"window from the file (centre {centre:g}, width {width:g})"
        else:
            low, high = np.percentile(arr, [0.5, 99.5])
            window = "automatic window (0.5-99.5 percentile)"
        arr = np.clip((arr - low) / max(high - low, 1e-6), 0, 1) * 255
        if str(ds.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            arr = 255 - arr
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
    else:
        img = Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    study_date = str(ds.get("StudyDate", "") or "")
    info = {"source": "DICOM, converted to PNG (header not stored)", "dicom_window": window,
            "dicom_study_date": f"{study_date[:4]}-{study_date[4:6]}-{study_date[6:8]}" if len(study_date) == 8
            and study_date.isdigit() else None}
    return buf.getvalue(), info


def validate_upload(content: bytes, modality: str) -> tuple:
    """Return (content_to_store, suffix, info) for an accepted upload, or raise UploadError."""
    if not content:
        raise UploadError(400, "The file is empty")
    suffix = _sniff(content)
    if suffix not in ALLOWED[modality]:
        allowed = ", ".join(sorted(ALLOWED[modality]))
        raise UploadError(415, f"{modality} accepts {allowed} files")
    limit = LIMITS.get(suffix, MAX_IMAGE_BYTES)
    if len(content) > limit:
        raise UploadError(413, f"The file is larger than {limit // (1024 * 1024)} MB")
    info = {"source": {".mp4": "MP4 video clip", ".webm": "WebM video clip", ".nii": "NIfTI volume",
                       ".nii.gz": "NIfTI volume"}.get(suffix, "image file")}
    if suffix.startswith(".nii"):
        _check_nifti(content, suffix)
    elif suffix == ".dcm":
        content, info = dicom_to_png(content, modality)
        _check_image(content)
        suffix = ".png"
    elif suffix in (".mp4", ".webm"):
        pass  # no decoder here; the clip is stored for the ultrasound model that is in development
    else:
        _check_image(content)
    return content, suffix, info
