"""Client input must not reach files on the server, and errors must not reveal internals."""

import base64
import io

import pytest
from PIL import Image

import server
from xai import report_generator

ENDPOINTS = ["/api/predict", "/api/explain", "/api/report/pdf"]
EXPORT = "/api/report/export-custom-pdf"
OUTSIDE_IMAGE = server.BASE_DIR / "docs" / "images" / "confusion_matrix_v3_cv.png"

TRAVERSAL = [
    ("../docs/images", OUTSIDE_IMAGE.name),
    ("normal/../../docs/images", OUTSIDE_IMAGE.name),
    ("..", "docs/images/" + OUTSIDE_IMAGE.name),
    ("..\\docs\\images", OUTSIDE_IMAGE.name),
    ("normal", "../../docs/images/" + OUTSIDE_IMAGE.name),
    ("normal", "..\\..\\docs\\images\\" + OUTSIDE_IMAGE.name),
    ("normal", str(OUTSIDE_IMAGE)),
    (str(OUTSIDE_IMAGE.parent), OUTSIDE_IMAGE.name),
    (".", "README.md"),
    ("..", "README.md"),
    ("..", "server.py"),
    ("normal", "10.png\0"),
    ("normal", "a" * 5000 + ".png"),
]


@pytest.fixture(autouse=True)
def bundled_samples(monkeypatch, tmp_path):
    """Use samples/ even when the full dataset is present, so the relative paths below are right."""
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)


def png_uri(size=(8, 8)):
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_the_target_of_the_attempts_exists():
    assert OUTSIDE_IMAGE.is_file()


@pytest.mark.parametrize("cls, name", TRAVERSAL)
def test_lookup_never_leaves_the_class_folder(cls, name):
    assert server.find_sample_image_path(cls, name) is None


@pytest.mark.parametrize("url", ENDPOINTS)
@pytest.mark.parametrize("cls, name", TRAVERSAL)
def test_traversal_in_form_fields(random_client, url, cls, name):
    assert random_client.post(url, data={"sample_class": cls, "sample_filename": name}).status_code in (400, 404)


@pytest.mark.parametrize("path", [
    "../server.py", "..%2Fserver.py", "%2e%2e/server.py", "%2e%2e/README.md", "./README.md", "%2e/README.md",
    "normal/..%2F..%2Fserver.py", "normal/..%5C..%5Cserver.py", "..%5Cdocs%5Cimages/confusion_matrix_v3_cv.png",
    "normal/%2e%2e%2f%2e%2e%2fserver.py", "normal/10.png%00",
])
def test_traversal_in_the_url(client, path):
    assert client.get("/api/sample-image/" + path).status_code in (400, 404)


def test_symlink_out_of_the_folder(monkeypatch, tmp_path):
    (tmp_path / "test" / "normal").mkdir(parents=True)
    try:
        (tmp_path / "test" / "normal" / "link.png").symlink_to(OUTSIDE_IMAGE)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    assert server.find_sample_image_path("normal", "link.png") is None


@pytest.mark.parametrize("cls", ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"])
def test_listed_samples_are_still_served(client, cls):
    for name in client.get("/api/samples").json()["samples"][cls]:
        assert client.get(f"/api/sample-image/{cls}/{name}").status_code == 200


# --- custom PDF export -----------------------------------------------------------------------

@pytest.mark.parametrize("key", ["original_image_base64", "gradcam_image_base64"])
@pytest.mark.parametrize("value", [str(OUTSIDE_IMAGE), "file:///etc/hosts", "http://localhost/a.png", "//host/share/a.png",
                                   "data:image/png;base64,***", 5, ["a"]])
def test_export_does_not_open_paths(client, key, value):
    assert client.post(EXPORT, json={key: value}).status_code == 400


def test_export_rejects_other_content_and_huge_images(client):
    text = "data:image/png;base64," + base64.b64encode(b"hello").decode()
    assert client.post(EXPORT, json={"original_image_base64": text}).status_code == 415
    assert client.post(EXPORT, json={"original_image_base64": png_uri((5000, 4000))}).status_code == 413


def test_export_still_accepts_data_uris(client):
    r = client.post(EXPORT, json={"original_image_base64": png_uri(), "gradcam_image_base64": png_uri()})
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF")


IMG_TAG = f'<img src="{OUTSIDE_IMAGE.as_posix()}" width="50" height="50"/>'


@pytest.mark.parametrize("payload", [
    *({"nlp_data": {key: IMG_TAG}} for key in ("primary_explanation", "model_summary", "next_step", "attention_text")),
    {"prediction_data": {"predicted_class": IMG_TAG, "confidence": 0.5}},
    {"prediction_data": {"probabilities": {IMG_TAG: 0.5}}},
    {"nlp_data": {"metadata": {"predicted_class": IMG_TAG}}},
    {"features": {"location": IMG_TAG}},
    {"scan_id": IMG_TAG},
    {"patient_id": IMG_TAG},
])
def test_markup_in_text_is_printed_not_interpreted(client, payload):
    """ReportLab would load the file named in an <img> tag."""
    r = client.post(EXPORT, json=payload)
    assert r.status_code == 200
    assert r.content.count(b"/Subtype /Image") == 1  # only the blank placeholder


def test_report_generator_does_not_open_paths():
    assert report_generator._image_to_pil(str(OUTSIDE_IMAGE)).size == (256, 256)  # the blank placeholder


# --- error messages and CORS -----------------------------------------------------------------

SECRET = "C:/private/path/secret.txt"


def fail(*args, **kwargs):
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("url", ENDPOINTS)
def test_internal_errors_are_logged_not_returned(random_client, monkeypatch, caplog, url):
    monkeypatch.setattr(server, "predict", fail)
    r = random_client.post(url, data={"sample_class": "normal", "sample_filename": "10.png"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error"}
    assert SECRET in caplog.text


def test_export_internal_error(client, monkeypatch, caplog):
    monkeypatch.setattr(server, "generate_pdf_report", fail)
    r = client.post(EXPORT, json={})
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error"}
    assert SECRET in caplog.text


@pytest.mark.parametrize("payload", [
    {"prediction_data": "text"},
    {"prediction_data": {"confidence": "high"}},
    {"prediction_data": {"probabilities": ["a"]}},
    {"nlp_data": {"metadata": None}},
    {"nlp_data": {"next_step": 5}},
    {"features": ["a"]},
])
def test_unusable_export_payload_is_400(client, payload):
    r = client.post(EXPORT, json=payload)
    assert r.status_code == 400
    assert r.json() == {"detail": "The report data is not valid"}


@pytest.mark.parametrize("origin, allowed", [
    ("http://localhost:3000", True),
    ("http://127.0.0.1:8000", True),
    ("https://evil.example", False),
    ("http://localhost:3000.evil.example", False),
    ("null", False),
])
def test_cors(client, origin, allowed):
    header = client.get("/api/status", headers={"Origin": origin}).headers.get("access-control-allow-origin")
    assert header == (origin if allowed else None)


@pytest.mark.parametrize("value, expected", [
    ("https://a.example", ["https://a.example"]),
    (" https://a.example/ , https://b.example,", ["https://a.example", "https://b.example"]),
    ("", server.DEFAULT_ORIGINS.split(",")),
    (None, server.DEFAULT_ORIGINS.split(",")),
])
def test_allowed_origins_setting(monkeypatch, value, expected):
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    if value is not None:
        monkeypatch.setenv("ALLOWED_ORIGINS", value)
    assert server.allowed_origins() == expected


def test_no_wildcard_origin():
    assert "*" not in server.allowed_origins()
