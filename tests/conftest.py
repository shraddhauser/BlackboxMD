import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from backend.router import ModalityRouter, ModelUnavailable, Predictor
from backend.store import Store


def png_bytes(size=(64, 64), mode="L"):
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random(size[::-1]) * 255).astype("uint8")).convert(mode).save(buf, "PNG")
    return buf.getvalue()


def nifti_bytes(shape=(32, 32, 8), gz=True):
    import nibabel as nib

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("v.nii.gz" if gz else "v.nii")
        nib.save(nib.Nifti1Image(np.random.default_rng(0).random(shape).astype("float32"), np.eye(4)), str(path))
        return path.read_bytes()


def hotspot_cam(rows=slice(2, 8), cols=slice(24, 30), size=32):
    """A Grad-CAM-like map with one hot spot (default: upper right)."""
    cam = np.zeros((size, size), dtype=np.float32)
    cam[rows, cols] = 1.0
    return cam


def fake_predictor(prediction, probabilities, version="test-model", cam=None):
    def predict(path):
        assert Path(path).is_file()
        return {"prediction": prediction, "probability": probabilities[prediction], "probabilities": probabilities,
                "gradcam": Image.new("RGB", (32, 32), "red"), "cam": hotspot_cam() if cam is None else cam}
    return Predictor(predict=predict, model_version=version)


class Unavailable:
    def __init__(self, reason):
        self.reason = reason


class StubRouter(ModalityRouter):
    """Router whose models are given per modality; an Unavailable entry raises ModelUnavailable."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def predictor(self, modality):
        entry = self.table.get(modality)
        if entry is None or isinstance(entry, Unavailable):
            raise ModelUnavailable(entry.reason if entry else f"{modality} model weights not found")
        return entry


@pytest.fixture
def make_client(tmp_path):
    def make(table):
        return TestClient(create_app(store=Store(tmp_path / "data"), router=StubRouter(table),
                                     frontend_dir=tmp_path / "no-frontend"))
    return make


@pytest.fixture
def client(make_client):
    return make_client({
        "CT": fake_predictor("adenocarcinoma", {"adenocarcinoma": 0.95, "large.cell.carcinoma": 0.03,
                                                "normal": 0.01, "squamous.cell.carcinoma": 0.01}),
        "XRAY": fake_predictor("PNEUMONIA", {"NORMAL": 0.35, "PNEUMONIA": 0.65}),
        "MRI": fake_predictor("NOR", {"NOR": 0.9, "MINF": 0.04, "DCM": 0.02, "HCM": 0.02, "RV": 0.02}),
    })


def dicom_bytes(modality="CT", size=(48, 40), window=(40, 400), monochrome1=False, frames=1):
    """A small synthetic DICOM file with a made-up patient name (it must not be stored)."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName, ds.PatientID, ds.Modality, ds.StudyDate = "Test^Secret", "SECRET-ID-123", modality, "20250102"
    ds.Rows, ds.Columns = size[1], size[0]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME1" if monochrome1 else "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    arr = (np.random.default_rng(0).random((frames, size[1], size[0]) if frames > 1 else (size[1], size[0]))
           * 2000).astype(np.int16)
    if frames > 1:
        ds.NumberOfFrames = frames
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def mp4_bytes(n=2048):
    return b"\0\0\0\x18ftypmp42" + b"\0" * n


def upload(client, modality="CT", patient_ref="P001", content=None, filename="scan.png", scan_date=None):
    content = png_bytes() if content is None else content
    data = {"modality": modality, "patient_ref": patient_ref}
    if scan_date:
        data["scan_date"] = scan_date
    return client.post("/studies", data=data, files={"file": (filename, content, "application/octet-stream")})
