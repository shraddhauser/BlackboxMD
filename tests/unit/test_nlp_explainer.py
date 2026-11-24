import numpy as np
import pytest
from report_checks import (all_text, assert_no_anatomy, assert_no_region_or_activation,
                           assert_summary_matches_features)

from xai.feature_extractor import extract_heatmap_features
from xai.nlp_explainer import (DISCLAIMER, EMPTY_MAP_TEXT, LOCATION_NOTE, NO_MAP_TEXT, NORMAL_ATTENTION_TEXT,
                               clean_class_name, generate_clinical_explanation, get_base_diagnosis)

CLASSES = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]
FOLDERS = {
    "adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib": "Adenocarcinoma",
    "large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa": "Large Cell Carcinoma",
    "normal": "Normal (Non-Malignant)",
    "squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa": "Squamous Cell Carcinoma",
}


def features_at(cy, cx, sigma=20):
    y, x = np.ogrid[:256, :256]
    return extract_heatmap_features(np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2)))


@pytest.mark.parametrize("folder, expected", [*FOLDERS.items(),
                                              ("adenocarcinoma", "Adenocarcinoma"),
                                              ("large.cell.carcinoma", "Large Cell Carcinoma"),
                                              ("squamous.cell.carcinoma", "Squamous Cell Carcinoma")])
def test_clean_class_name(folder, expected):
    assert clean_class_name(folder) == expected


def test_base_diagnosis():
    assert get_base_diagnosis("normal") == "Normal Pulmonary Tissue"
    assert get_base_diagnosis("adenocarcinoma") == "Adenocarcinoma"


@pytest.mark.parametrize("cls", CLASSES)
def test_text_and_disclaimer(cls):
    out = generate_clinical_explanation(cls, 0.8, features_at(60, 60), {cls: 0.8})
    for key in ("primary_explanation", "model_summary", "patient_summary", "next_step"):
        assert out[key].strip()
    for text in (out["disclaimer"], out["model_summary"], out["patient_summary"]):
        assert "not a diagnosis" in text
        assert "clinician review" in text


@pytest.mark.parametrize("folder", FOLDERS)
def test_no_location_from_folder_names(folder):
    """The Kaggle folder names carry a lobe/hilum and a tumour stage; none of it may reach the text."""
    text = all_text(generate_clinical_explanation(folder, 0.8, features_at(60, 60), {f: 0.25 for f in FOLDERS}))
    assert_no_anatomy(text)
    for word in ("T1", "T2", "N0", "N2", "M0", "IIIa", "Ib"):
        assert word not in text


@pytest.mark.parametrize("map_shown", [True, False])
@pytest.mark.parametrize("cy, cx", [(40, 40), (128, 128), (200, 200)])
@pytest.mark.parametrize("cls", ["normal"])
def test_normal_mentions_no_region_and_no_activation(cls, cy, cx, map_shown):
    out = generate_clinical_explanation(cls, 0.9, features_at(cy, cx), {"normal": 0.9, "adenocarcinoma": 0.1},
                                        map_shown=map_shown)
    assert_no_region_or_activation(all_text(out))
    assert_summary_matches_features(out, None)
    assert out["attention_text"] == (NORMAL_ATTENTION_TEXT if map_shown else NO_MAP_TEXT)
    assert out["location_note"] is None


def test_normal_attention_wording():
    assert NORMAL_ATTENTION_TEXT == "Model attention map shown for transparency; no abnormality predicted."


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("sigma", [5, 25, 90])
@pytest.mark.parametrize("cy, cx", [(40, 40), (40, 210), (210, 40), (210, 210), (128, 128), (40, 128), (128, 210)])
def test_summary_and_feature_list_agree(cls, cy, cx, sigma):
    features = features_at(cy, cx, sigma)
    out = generate_clinical_explanation(cls, 0.734, features, {c: 0.25 for c in CLASSES})
    assert_summary_matches_features(out, None if cls == "normal" else features)
    assert_no_anatomy(all_text(out))


@pytest.mark.parametrize("map_shown, expected", [(True, EMPTY_MAP_TEXT), (False, NO_MAP_TEXT)])
def test_nothing_is_invented_without_features(map_shown, expected):
    out = generate_clinical_explanation("adenocarcinoma", 0.8, None, map_shown=map_shown)
    assert_summary_matches_features(out, None)
    assert out["attention_text"] == expected
    assert out["location_note"] is None


def test_location_note_accompanies_a_location():
    out = generate_clinical_explanation("adenocarcinoma", 0.8, features_at(40, 40))
    assert out["location_note"] == LOCATION_NOTE == (
        "Locations refer to image coordinates; single 2D slices without orientation metadata "
        "cannot determine anatomical side or lobe.")


def test_runner_up_only_from_ten_percent():
    probs = {"adenocarcinoma": 0.85, "normal": 0.09, "large.cell.carcinoma": 0.06}
    assert "Second most likely" not in generate_clinical_explanation("adenocarcinoma", 0.85, None, probs)["model_summary"]
    probs = {"adenocarcinoma": 0.7, "large.cell.carcinoma": 0.2, "normal": 0.1}
    summary = generate_clinical_explanation("adenocarcinoma", 0.7, None, probs)["model_summary"]
    assert "Large Cell Carcinoma (20.0%)" in summary
    assert summary.endswith(DISCLAIMER)
