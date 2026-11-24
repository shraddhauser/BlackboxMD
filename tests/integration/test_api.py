import base64
import io

import pytest
from PIL import Image
from report_checks import (all_text, assert_no_anatomy, assert_no_region_or_activation,
                           assert_summary_matches_features)

import server
from ml_common import CANONICAL_CLASSES as CLASSES
from xai.nlp_explainer import NO_MAP_TEXT

ENDPOINTS = ["/api/predict", "/api/explain", "/api/report/pdf"]


def upload(content, name="scan.png"):
    return {"file": (name, content, "image/png")}


def image_bytes(fmt, size=(32, 32)):
    buf = io.BytesIO()
    Image.effect_noise(size, 60).convert("RGB").save(buf, fmt)
    return buf.getvalue()


def sample_form(path):
    return {"sample_class": path.parent.name, "sample_filename": path.name}


def check_predict_schema(body):
    assert body["predicted_class"] in CLASSES
    assert isinstance(body["clean_class"], str) and body["clean_class"]
    assert 0 <= body["confidence_percentage"] <= 100
    assert set(body["probabilities"]) == set(CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["original_image_base64"].startswith("data:image/png;base64,")


def check_explain_schema(body):
    assert body["explanations"]["gradcam"]["overlay_base64"].startswith("data:image/png;base64,")
    nlp = body["nlp_explanation"]
    assert nlp["primary_explanation"]
    assert "not a diagnosis" in nlp["model_summary"]
    assert_summary_matches_features(nlp, body["heatmap_features"])
    assert_no_anatomy(all_text(body))
    if body["predicted_class"] == "normal":
        assert_no_region_or_activation(all_text(nlp))


# --- no model needed -------------------------------------------------------------------------

def test_index_is_served(client):
    assert client.get("/").status_code == 200


def test_samples_list_four_classes(client):
    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.json()["samples"]
    assert set(samples) == set(CLASSES)
    assert all(samples.values())


def test_sample_image(client):
    assert client.get("/api/sample-image/normal/10.png").status_code == 200
    assert client.get("/api/sample-image/normal/nope.png").status_code == 404


@pytest.mark.parametrize("url", ENDPOINTS)
@pytest.mark.parametrize("kind", ["corrupted", "empty", "truncated"])
def test_bad_image_is_415(client, url, kind, corrupted_bytes, tiny_png_bytes):
    content = {"corrupted": corrupted_bytes, "empty": b"", "truncated": tiny_png_bytes[:60]}[kind]
    assert client.post(url, files=upload(content)).status_code == 415


@pytest.mark.parametrize("url", ENDPOINTS)
def test_truncated_jpeg_is_400(client, url):
    # verify() accepts it, decoding the pixels does not
    assert client.post(url, files=upload(image_bytes("JPEG", (200, 200))[:700])).status_code == 400


@pytest.mark.parametrize("url", ENDPOINTS)
@pytest.mark.parametrize("fmt", ["GIF", "BMP", "WEBP"])
def test_other_image_formats_are_415(client, url, fmt):
    # named .png on purpose: the content decides, not the extension
    assert client.post(url, files=upload(image_bytes(fmt))).status_code == 415


@pytest.mark.parametrize("url", ENDPOINTS)
def test_upload_size_limit(client, url, tiny_png_bytes):
    limit = 5 * 1024 * 1024
    too_big = tiny_png_bytes + b"0" * (limit + 1 - len(tiny_png_bytes))
    r = client.post(url, files=upload(too_big))
    assert r.status_code == 413
    assert "5 MB" in r.json()["detail"]


def test_upload_at_the_size_limit_is_accepted(random_client, tiny_png_bytes):
    exact = tiny_png_bytes + b"0" * (5 * 1024 * 1024 - len(tiny_png_bytes))
    assert random_client.post("/api/predict", files=upload(exact)).status_code == 200


def test_jpeg_upload_is_accepted(random_client):
    assert random_client.post("/api/predict", files=upload(image_bytes("JPEG"), "scan.jpg")).status_code == 200


@pytest.mark.parametrize("url", ENDPOINTS)
@pytest.mark.parametrize("form", [{"sample_class": "unknown", "sample_filename": "10.png"},
                                  {"sample_class": "normal", "sample_filename": "nope.png"}])
def test_unknown_sample_is_404(client, url, form):
    assert client.post(url, data=form).status_code == 404


@pytest.mark.parametrize("url", ENDPOINTS)
@pytest.mark.parametrize("form", [{}, {"sample_class": "normal"}, {"sample_filename": "10.png"}])
def test_missing_fields_is_400(client, url, form):
    assert client.post(url, data=form).status_code == 400


@pytest.mark.parametrize("method", ["bogus", "gradcam,bogus", "gradcam,", "gradcam;shap"])
def test_invalid_method_is_400(random_client, tiny_png_bytes, method):
    r = random_client.post("/api/explain", files=upload(tiny_png_bytes), data={"method": method})
    assert r.status_code == 400


# --- degraded mode (weights not downloaded) --------------------------------------------------

def test_status_says_degraded(no_weights_client):
    r = no_weights_client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False
    assert body["model_checkpoint_exists"] is False
    assert "not available" in body["message"]


@pytest.mark.parametrize("url", ENDPOINTS)
def test_no_prediction_without_weights(no_weights_client, tiny_png_bytes, url):
    r = no_weights_client.post(url, files=upload(tiny_png_bytes))
    assert r.status_code == 503
    assert "download_weights" in r.json()["detail"]


def test_unreadable_checkpoint_is_degraded(no_weights_client, monkeypatch, tmp_path):
    from xai import xai_engine
    broken = tmp_path / "broken.pth"
    broken.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(xai_engine, "MODEL_PATH", str(broken))
    assert no_weights_client.get("/api/status").json()["status"] == "degraded"


# --- response schemas, with an untrained model -----------------------------------------------

def test_status_fields(random_client):
    body = random_client.get("/api/status").json()
    assert body["status"] == "online"
    assert body["model_loaded"] is True
    assert body["num_classes"] == 4
    assert set(body["classes"]) == set(CLASSES)


def test_predict_schema(random_client, sample_image_path):
    r = random_client.post("/api/predict", data=sample_form(sample_image_path))
    assert r.status_code == 200
    check_predict_schema(r.json())


def test_predict_upload(random_client, tiny_png_bytes):
    r = random_client.post("/api/predict", files=upload(tiny_png_bytes))
    assert r.status_code == 200
    check_predict_schema(r.json())


def test_explain_gradcam(random_client, sample_image_path):
    r = random_client.post("/api/explain", data={**sample_form(sample_image_path), "method": "gradcam"})
    assert r.status_code == 200
    check_explain_schema(r.json())


@pytest.fixture
def predicting(random_client, monkeypatch):
    """Make the API predict a given class, whatever the image."""
    def set_class(cls):
        probs = {c: (0.7 if c == cls else 0.1) for c in CLASSES}
        monkeypatch.setattr(server, "predict", lambda *a, **k: (CLASSES.index(cls), 0.7, probs))
        return random_client
    return set_class


def test_normal_result_never_mentions_a_region_or_high_activation(predicting, sample_image_path):
    r = predicting("normal").post("/api/explain", data={**sample_form(sample_image_path), "method": "gradcam"})
    body = r.json()
    assert body["predicted_class"] == "normal"
    assert body["heatmap_features"] is None
    assert body["explanations"]["gradcam"]["features"] is None
    assert body["explanations"]["gradcam"]["overlay_base64"]  # the map itself is still shown
    assert "Model attention map shown for transparency; no abnormality predicted." in body["nlp_explanation"]["primary_explanation"]
    assert_no_region_or_activation(all_text(body))


@pytest.mark.parametrize("method", ["gradcam", "none"])
@pytest.mark.parametrize("cls", CLASSES)
def test_summary_never_contradicts_the_feature_list(predicting, cls, method):
    r = predicting(cls).post("/api/explain", data={"sample_class": "normal", "sample_filename": "10.png", "method": method})
    body = r.json()
    features = body["heatmap_features"]
    assert_summary_matches_features(body["nlp_explanation"], features)
    assert (body["nlp_explanation"]["attention_text"] == NO_MAP_TEXT) == (method == "none")
    if method == "none" or cls == "normal":
        assert features is None
    else:
        assert features == body["explanations"]["gradcam"]["features"]


def test_overlay_has_the_size_of_the_upload(random_client):
    r = random_client.post("/api/explain", files=upload(image_bytes("PNG", (310, 170))), data={"method": "gradcam"})
    data = r.json()["explanations"]["gradcam"]["overlay_base64"].split(",", 1)[1]
    assert Image.open(io.BytesIO(base64.b64decode(data))).size == (310, 170)


@pytest.mark.parametrize("url", ENDPOINTS)
def test_too_many_pixels_is_413(client, url):
    buf = io.BytesIO()
    Image.new("L", (5000, 4000)).save(buf, "PNG")  # 20 megapixels, but a small file
    r = client.post(url, files=upload(buf.getvalue()))
    assert r.status_code == 413
    assert "megapixels" in r.json()["detail"]


@pytest.mark.parametrize("name", ["scan.png", "स्कैन.png", "a" * 300 + ".png"])
def test_pdf_report(random_client, tiny_png_bytes, name):
    r = random_client.post("/api/report/pdf", files=upload(tiny_png_bytes, name))
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")


def test_pdf_report_markup_in_ids(random_client, tiny_png_bytes):
    r = random_client.post("/api/report/pdf", files=upload(tiny_png_bytes),
                           data={"scan_id": "<b>1 & 2", "patient_id": "<i>x"})
    assert r.status_code == 200
    assert r.headers["content-disposition"].isascii()


def test_pdf_report_very_long_id_is_422(random_client, tiny_png_bytes):
    r = random_client.post("/api/report/pdf", files=upload(tiny_png_bytes), data={"patient_id": "x" * 20000})
    assert r.status_code == 422


# --- trained checkpoint ----------------------------------------------------------------------

@pytest.mark.requires_weights
def test_real_status(client):
    body = client.get("/api/status").json()
    assert body["status"] == "online"
    assert body["model_loaded"] is True


@pytest.mark.requires_weights
def test_real_predict(client, sample_image_path):
    r = client.post("/api/predict", data=sample_form(sample_image_path))
    assert r.status_code == 200
    check_predict_schema(r.json())


@pytest.mark.requires_weights
def test_real_explain_gradcam(client, sample_image_path):
    r = client.post("/api/explain", data={**sample_form(sample_image_path), "method": "gradcam"})
    assert r.status_code == 200
    check_explain_schema(r.json())


@pytest.mark.requires_weights
def test_real_pdf_report(client, sample_image_path):
    r = client.post("/api/report/pdf", data=sample_form(sample_image_path))
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
