from pathlib import Path

import pytest

from backend.router import CONFIDENT_AT
from backend.uploads import MAX_IMAGE_BYTES
from reporting import DISCLAIMER, SECTION_TITLES, UNCERTAIN_TEXT
from tests.conftest import Unavailable, fake_predictor, nifti_bytes, png_bytes, upload

FINDINGS_KEYS = {"study_id", "patient_ref", "modality", "findings", "model_version"}
FINDING_KEYS = {"id", "code", "probability", "status", "evidence"}


# POST /studies

def test_upload_returns_study(client):
    r = upload(client)
    assert r.status_code == 201
    body = r.json()
    assert body["modality"] == "CT" and body["patient_ref"] == "P001" and body["status"] == "uploaded"
    assert len(body["study_id"]) == 32


@pytest.mark.parametrize("modality", ["PET", "ct", "", "X-RAY"])
def test_unknown_modality_is_422(client, modality):
    assert upload(client, modality=modality).status_code == 422


@pytest.mark.parametrize("ref", ["", "a b", "../x", "x/y", "a" * 65, "name@mail"])
def test_bad_patient_ref_is_422(client, ref):
    assert upload(client, patient_ref=ref).status_code == 422


def test_non_image_is_415(client):
    assert upload(client, content=b"hello, not an image").status_code == 415


def test_type_comes_from_content_not_name(client):
    assert upload(client, content=b"plain text", filename="looks.png").status_code == 415
    assert upload(client, content=png_bytes(), filename="looks.txt").status_code == 201


def test_broken_png_is_400(client):
    assert upload(client, content=png_bytes()[:40]).status_code == 400


def test_too_large_is_413(client):
    big = png_bytes() + b"\0" * (MAX_IMAGE_BYTES + 1)
    assert upload(client, content=big).status_code == 413


@pytest.mark.parametrize("modality", ["CT", "XRAY"])
def test_nifti_only_for_mri(client, modality):
    assert upload(client, modality=modality, content=nifti_bytes(), filename="v.nii.gz").status_code == 415


@pytest.mark.parametrize("gz", [True, False])
def test_mri_accepts_3d_nifti(client, gz):
    assert upload(client, modality="MRI", content=nifti_bytes(gz=gz), filename="v.nii").status_code == 201


def test_mri_refuses_4d_nifti(client):
    r = upload(client, modality="MRI", content=nifti_bytes(shape=(16, 16, 4, 3)))
    assert r.status_code == 400 and "3D" in r.json()["detail"]


# POST /patients/{ref}/analyze

def analyze(client, ref="P001"):
    return client.post(f"/patients/{ref}/analyze")


def test_analyze_unknown_patient_is_404(client):
    assert analyze(client, "NOBODY").status_code == 404


def test_analyze_bad_ref_is_422(client):
    assert analyze(client, "a%20b").status_code == 422


def test_findings_json_has_exact_format(client):
    upload(client, "CT")
    body = analyze(client).json()
    assert len(body["studies"]) == 1
    fj = body["studies"][0]
    assert set(fj) == FINDINGS_KEYS
    assert fj["modality"] == "CT" and fj["patient_ref"] == "P001" and fj["model_version"] == "test-model"
    for f in fj["findings"]:
        assert set(f) == FINDING_KEYS
        assert set(f["evidence"]) == {"heatmap"}
        assert 0 <= f["probability"] <= 1
        assert f["status"] in {"confident", "uncertain"}


def test_router_sends_each_study_to_its_modality(client):
    for m in ("CT", "XRAY", "MRI"):
        upload(client, m)
    studies = analyze(client).json()["studies"]
    assert {s["modality"]: s["findings"][0]["code"] for s in studies} == {
        "CT": "adenocarcinoma", "XRAY": "PNEUMONIA", "MRI": "NOR"}


def test_confident_and_uncertain_status(client):
    upload(client, "CT")    # top 0.95
    upload(client, "XRAY")  # top 0.65, second 0.35
    studies = {s["modality"]: s for s in analyze(client).json()["studies"]}
    ct, xr = studies["CT"]["findings"], studies["XRAY"]["findings"]
    assert len(ct) == 1 and ct[0]["status"] == "confident" and ct[0]["probability"] >= CONFIDENT_AT
    assert [f["code"] for f in xr] == ["PNEUMONIA", "NORMAL"]
    assert all(f["status"] == "uncertain" for f in xr)
    assert xr[0]["evidence"]["heatmap"].endswith("/heatmap.png") and xr[1]["evidence"]["heatmap"] is None


def test_heatmap_is_served(client):
    sid = upload(client).json()["study_id"]
    url = analyze(client).json()["studies"][0]["findings"][0]["evidence"]["heatmap"]
    assert url == f"/studies/{sid}/heatmap.png"
    r = client.get(url)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_heatmap_before_analysis_is_404(client):
    sid = upload(client).json()["study_id"]
    assert client.get(f"/studies/{sid}/heatmap.png").status_code == 404


@pytest.mark.parametrize("bad", ["..", "..%2F..%2Fsecret", "abc", "0" * 31, "g" * 32])
def test_bad_ids_are_404(client, bad):
    assert client.get(f"/studies/{bad}/heatmap.png").status_code == 404
    assert client.get(f"/reports/{bad}").status_code == 404


def test_missing_model_is_reported_not_crashed(make_client):
    c = make_client({"CT": fake_predictor("normal", {"normal": 0.9, "adenocarcinoma": 0.1}),
                     "XRAY": Unavailable("XRAY model weights not found (best_model.pth)")})
    upload(c, "CT")
    upload(c, "XRAY")
    body = c.post("/patients/P001/analyze").json()
    xr = [s for s in body["studies"] if s["modality"] == "XRAY"][0]
    assert xr["status"] == "not_analysed" and "weights not found" in xr["reason"]
    text = c.get(body["report_url"], params={"format": "text"}).text
    assert "Not analysed: XRAY model weights not found" in text
    assert "Review the studies that were not analysed without model support." in text


def test_model_crash_gives_generic_reason(make_client):
    def boom(path):
        raise RuntimeError("secret internal detail")
    from backend.router import Predictor
    c = make_client({"CT": Predictor(predict=boom, model_version="x")})
    upload(c, "CT")
    s = c.post("/patients/P001/analyze").json()["studies"][0]
    assert s["status"] == "not_analysed" and "secret" not in s["reason"]


def test_patients_are_kept_apart(client):
    upload(client, "CT", "P001")
    upload(client, "MRI", "P002")
    assert [s["modality"] for s in analyze(client, "P001").json()["studies"]] == ["CT"]


# GET /reports/{id}

def test_report_json_and_text(client):
    for m in ("CT", "XRAY", "MRI"):
        upload(client, m)
    rid = analyze(client).json()["report_id"]
    rep = client.get(f"/reports/{rid}").json()
    assert [s["title"] for s in rep["sections"]] == SECTION_TITLES
    assert rep["disclaimer"] == DISCLAIMER and rep["patient_ref"] == "P001"
    text = client.get(f"/reports/{rid}", params={"format": "text"}).text
    assert "DECISION SUPPORT ONLY - NOT A DIAGNOSIS" in text
    assert UNCERTAIN_TEXT in text  # the X-ray stub is below the confidence threshold
    positions = [text.index(f"{n}. {t.upper()}") for n, t in enumerate(SECTION_TITLES, start=1)]
    assert positions == sorted(positions)


def test_unknown_report_is_404(client):
    assert client.get("/reports/" + "a" * 32).status_code == 404


def test_storage_stays_inside_data_dir(client, tmp_path):
    upload(client, patient_ref="P001")
    analyze(client)
    files = [p for p in Path(tmp_path).rglob("*") if p.is_file()]
    assert files and all((tmp_path / "data") in p.parents for p in files)


def test_studies_keep_upload_order_within_one_second(client):
    order = ["MRI", "CT", "XRAY", "CT"]
    for m in order:
        upload(client, m)
    assert [s["modality"] for s in analyze(client).json()["studies"]] == order
