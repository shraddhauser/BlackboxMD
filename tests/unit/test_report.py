import pytest
from PIL import Image

from xai.nlp_explainer import generate_clinical_explanation
from xai.report_generator import generate_pdf_report

PROBS = {"adenocarcinoma": 0.7, "large.cell.carcinoma": 0.2, "normal": 0.06, "squamous.cell.carcinoma": 0.04}
FEATURES = {"location": "Lower Left Lung", "activation_level": "Moderate", "region_size_pct": 12.0,
            "activation_intensity": 0.61, "concentration": "High (Focal)"}
IMAGE = Image.new("RGB", (64, 64), (40, 40, 40))


def build(**ids):
    nlp = generate_clinical_explanation("adenocarcinoma", 0.7, FEATURES, PROBS)
    prediction = {"predicted_class": "adenocarcinoma", "confidence": 0.7, "probabilities": PROBS}
    return generate_pdf_report(IMAGE, IMAGE, prediction, FEATURES, nlp, **ids)


def test_returns_pdf_bytes():
    pdf = build()
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF")


@pytest.mark.parametrize("text", ["<b>x & y", "स्कैन", ""], ids=["markup", "unicode", "empty"])
def test_odd_ids_do_not_break_the_report(text):
    assert build(scan_id=text, patient_id=text).startswith(b"%PDF")
