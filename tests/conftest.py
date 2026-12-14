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


def fake_predictor(prediction, probabilities, version="test-model"):
    def predict(path):
        assert Path(path).is_file()
        return {"prediction": prediction, "probability": probabilities[prediction], "probabilities": probabilities,
                "gradcam": Image.new("RGB", (32, 32), "red")}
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
        return TestClient(create_app(store=Store(tmp_path / "data"), router=StubRouter(table)))
    return make


@pytest.fixture
def client(make_client):
    return make_client({
        "CT": fake_predictor("adenocarcinoma", {"adenocarcinoma": 0.95, "large.cell.carcinoma": 0.03,
                                                "normal": 0.01, "squamous.cell.carcinoma": 0.01}),
        "XRAY": fake_predictor("PNEUMONIA", {"NORMAL": 0.35, "PNEUMONIA": 0.65}),
        "MRI": fake_predictor("NOR", {"NOR": 0.9, "MINF": 0.04, "DCM": 0.02, "HCM": 0.02, "RV": 0.02}),
    })


def upload(client, modality="CT", patient_ref="P001", content=None, filename="scan.png"):
    content = png_bytes() if content is None else content
    return client.post("/studies", data={"modality": modality, "patient_ref": patient_ref},
                       files={"file": (filename, content, "application/octet-stream")})
