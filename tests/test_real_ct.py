"""End-to-end with the real CT model.

Needs the CT weights and a sample slice, given by CT_SAMPLE_IMAGE (dataset images are not committed here), e.g.
BlackboxMD's samples/large.cell.carcinoma/000108.png. Skipped otherwise.
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.store import Store
from models.ct.common import WEIGHTS_PATH

SAMPLE = Path(os.environ.get("CT_SAMPLE_IMAGE", "missing-sample.png"))

pytestmark = [pytest.mark.requires_weights,
              pytest.mark.skipif(not WEIGHTS_PATH.is_file() or not SAMPLE.is_file(), reason="CT weights or sample missing")]


def test_real_ct_end_to_end(tmp_path):
    c = TestClient(create_app(store=Store(tmp_path)))
    r = c.post("/studies", data={"modality": "CT", "patient_ref": "DEMO-1"},
               files={"file": ("s.png", SAMPLE.read_bytes(), "image/png")})
    assert r.status_code == 201
    body = c.post("/patients/DEMO-1/analyze").json()
    fj = body["studies"][0]
    assert fj["findings"][0]["code"] == "large.cell.carcinoma"
    assert fj["model_version"].startswith(("ct/densenet121_v3@", "ct/densenet121_v2@sha256:68ff4b756801"))
    assert c.get(fj["findings"][0]["evidence"]["heatmap"]).status_code == 200
    text = c.get(body["report_url"], params={"format": "text"}).text
    assert "Large cell carcinoma" in text and "NOT A DIAGNOSIS" in text


XRAY_SAMPLE = Path(os.environ.get("XRAY_SAMPLE_IMAGE", "missing-sample.jpeg"))


@pytest.mark.skipif(not XRAY_SAMPLE.is_file(), reason="XRAY_SAMPLE_IMAGE not given")
def test_real_xray_end_to_end(tmp_path):
    from models.xray.common import WEIGHTS_PATH as XRAY_WEIGHTS
    if not XRAY_WEIGHTS.is_file():
        pytest.skip("X-ray weights missing")
    c = TestClient(create_app(store=Store(tmp_path)))
    r = c.post("/studies", data={"modality": "XRAY", "patient_ref": "DEMO-X"},
               files={"file": ("x.jpeg", XRAY_SAMPLE.read_bytes(), "image/jpeg")})
    assert r.status_code == 201
    fj = c.post("/patients/DEMO-X/analyze").json()["studies"][0]
    assert fj["findings"][0]["code"] in {"NORMAL", "PNEUMONIA"}
    assert fj["model_version"].startswith("xray/densenet121@sha256:")
