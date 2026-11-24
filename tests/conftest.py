import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import ml_common
import server
from xai import xai_engine

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def pytest_collection_modifyitems(items):
    if not Path(xai_engine.MODEL_PATH).exists():
        skip = pytest.mark.skip(reason=f"{xai_engine.MODEL_PATH} not found")
        for item in items:
            if "requires_weights" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(params=ml_common.CANONICAL_CLASSES)
def sample_image_path(request):
    """One bundled image per class."""
    return sorted((SAMPLES / request.param).glob("*.png"))[0]


@pytest.fixture(scope="session")
def tiny_png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (90, 120, 60)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def corrupted_bytes():
    return b"not an image"


@pytest.fixture(scope="session")
def random_model():
    """Untrained DenseNet-121 with 4 outputs: fast, and needs no weights file."""
    torch.manual_seed(0)
    return ml_common.build_model(num_classes=4, pretrained=False).to(xai_engine.device).eval()


@pytest.fixture(scope="session")
def client():
    return TestClient(server.app)


@pytest.fixture
def random_client(client, random_model, monkeypatch):
    """The API served with the untrained model, so schemas can be tested without weights."""
    monkeypatch.setattr(server, "load_model", lambda: (random_model, list(ml_common.CANONICAL_CLASSES)))
    return client


@pytest.fixture
def no_weights_client(client, monkeypatch, tmp_path):
    """The API on a machine where the weights were never downloaded."""
    missing = str(tmp_path / "missing.pth")
    monkeypatch.setattr(xai_engine, "MODEL_PATH", missing)
    monkeypatch.setattr(xai_engine, "_cached_model", None)
    monkeypatch.setattr(server, "MODEL_PATH", missing)
    return client
