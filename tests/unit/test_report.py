import re

import pytest
from PIL import Image
from report_checks import QUADRANT, assert_no_anatomy, assert_no_region_or_activation

from xai import report_generator
from xai.nlp_explainer import LOCATION_NOTE, NORMAL_ATTENTION_TEXT, generate_clinical_explanation
from xai.report_generator import generate_pdf_report

PROBS = {"adenocarcinoma": 0.7, "large.cell.carcinoma": 0.2, "normal": 0.06, "squamous.cell.carcinoma": 0.04}
FEATURES = {"location": "image bottom-left quadrant", "attention_area_pct": 12.0,
            "attention_area_str": "12.0% of the image", "concentration": "Concentrated"}
IMAGE = Image.new("RGB", (64, 32), (40, 40, 40))


def build(cls="adenocarcinoma", features=FEATURES, **ids):
    nlp = generate_clinical_explanation(cls, 0.7, features, PROBS)
    prediction = {"predicted_class": cls, "confidence": 0.7, "probabilities": PROBS}
    return generate_pdf_report(IMAGE, IMAGE, prediction, features, nlp, **ids)


@pytest.fixture
def report_text(monkeypatch):
    """Build a report and return all the text placed in it, without markup."""
    def run(**kwargs):
        seen = []
        original = report_generator.Paragraph

        def spy(text, *args, **kw):
            seen.append(text)
            return original(text, *args, **kw)

        with monkeypatch.context() as m:
            m.setattr(report_generator, "Paragraph", spy)
            build(**kwargs)
        return re.sub(r"<[^>]+>", " ", "\n".join(seen))
    return run


def test_returns_pdf_bytes():
    pdf = build()
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF")


@pytest.mark.parametrize("text", ["<b>x & y", "स्कैन", ""], ids=["markup", "unicode", "empty"])
def test_odd_ids_do_not_break_the_report(text):
    assert build(scan_id=text, patient_id=text).startswith(b"%PDF")


def test_probability_bars_are_proportional():
    widths = [report_generator._probability_bar(p, width=200).contents[1].width for p in (0.0, 0.0002, 0.5, 1.0)]
    assert widths == pytest.approx([0, 0.04, 100, 200])


def test_location_comes_with_the_note(report_text):
    text = report_text()
    assert set(QUADRANT.findall(text)) == {"image bottom-left quadrant"}
    assert LOCATION_NOTE in text
    assert_no_anatomy(text)


def test_normal_report_has_no_region_or_activation(report_text):
    """Features are passed on purpose: the report must ignore them for a Normal prediction."""
    text = report_text(cls="normal")
    assert NORMAL_ATTENTION_TEXT in text
    assert_no_region_or_activation(text)
    assert_no_anatomy(text)


@pytest.mark.parametrize("cls", ["adenocarcinoma", "normal"])
def test_missing_features_are_not_filled_in(report_text, cls):
    text = report_text(cls=cls, features=None)
    assert QUADRANT.findall(text) == []
    assert "% of the image" not in text
