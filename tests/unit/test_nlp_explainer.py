import pytest

from xai.nlp_explainer import clean_class_name, generate_clinical_explanation, get_base_diagnosis

FEATURES = {"location": "Lower Left Lung", "activation_level": "Moderate", "region_size_pct": 12.0,
            "activation_intensity": 0.61, "concentration": "High (Focal)"}


@pytest.mark.parametrize("folder, expected", [
    # Kaggle folder names
    ("adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib", "Adenocarcinoma (Left Lower Lobe T2 N0 M0)"),
    ("large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa", "Large Cell Carcinoma (Left Hilum T2 N2 M0)"),
    ("normal", "Normal (Non-Malignant)"),
    ("squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa", "Squamous Cell Carcinoma (Left Hilum T1 N2 M0)"),
    # short names the model uses
    ("adenocarcinoma", "Adenocarcinoma"),
    ("large.cell.carcinoma", "Large Cell Carcinoma"),
    ("squamous.cell.carcinoma", "Squamous Cell Carcinoma"),
])
def test_clean_class_name(folder, expected):
    assert clean_class_name(folder) == expected


def test_base_diagnosis():
    assert get_base_diagnosis("normal") == "Normal Pulmonary Tissue"
    assert get_base_diagnosis("adenocarcinoma") == "Adenocarcinoma"


@pytest.mark.parametrize("cls", ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"])
def test_text_and_disclaimer(cls):
    out = generate_clinical_explanation(cls, 0.8, FEATURES, {cls: 0.8})
    for key in ("primary_explanation", "clinical_impression", "patient_summary", "recommended_action"):
        assert out[key].strip()
    for text in (out["disclaimer"], out["clinical_impression"]):  # the UI and the PDF show the impression
        assert "not a diagnosis" in text
        assert "clinician review" in text


def test_text_reports_the_given_values():
    text = generate_clinical_explanation("adenocarcinoma", 0.873, FEATURES)["primary_explanation"]
    assert "87.3%" in text
    assert "lower left" in text
    assert "12%" in text
