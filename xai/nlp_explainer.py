"""
BLACKBOX MD — Template-Based Explanation Module
Module 6 of the BlackBoxMD-XAI pipeline.

Turns the model output and the attention-map features into plain text with fixed templates.
It only repeats values it was given: no value is invented when something is missing, and model
attention is described as model attention, never as a finding.
"""

from typing import Dict, Any, Optional

DISCLAIMER = (
    "This is not a diagnosis. It is output from an AI research prototype and needs clinician review."
)
LOCATION_NOTE = (
    "Locations refer to image coordinates; single 2D slices without orientation metadata "
    "cannot determine anatomical side or lobe."
)
NORMAL_ATTENTION_TEXT = "Model attention map shown for transparency; no abnormality predicted."
NO_MAP_TEXT = "No model attention map was computed."
EMPTY_MAP_TEXT = "The model attention map is empty for this prediction."

# keyword in the dataset folder / checkpoint class name -> (display name, short name).
# Only the class is read from a name; the tumour site and stage in the Kaggle folder names are ignored.
_CLASSES = {
    "adeno": ("Adenocarcinoma", "Adenocarcinoma"),
    "large": ("Large Cell Carcinoma", "Large Cell Carcinoma"),
    "squamous": ("Squamous Cell Carcinoma", "Squamous Cell Carcinoma"),
    "normal": ("Normal (Non-Malignant)", "Normal Pulmonary Tissue"),
}


def _class_names(raw_class: str):
    lower = raw_class.lower()
    for keyword, names in _CLASSES.items():
        if keyword in lower:
            return names
    return (raw_class, raw_class)


def clean_class_name(raw_class: str) -> str:
    """Display name of a class from the dataset or a model checkpoint."""
    return _class_names(raw_class)[0]


def get_base_diagnosis(raw_class: str) -> str:
    """Short class name used inside sentences."""
    return _class_names(raw_class)[1]


def is_normal(raw_class: str) -> bool:
    return "normal" in raw_class.lower()


def attention_text(predicted_class: str, features: Optional[Dict[str, Any]], map_shown: bool) -> str:
    """The only sentence that describes the attention map."""
    if not map_shown:
        return NO_MAP_TEXT
    if is_normal(predicted_class):
        return NORMAL_ATTENTION_TEXT
    if not features:
        return EMPTY_MAP_TEXT
    return (f"The centre of model attention lies in the {features['location']}. Attention covers "
            f"{features['attention_area_str']} ({features['concentration'].lower()}).")


def generate_clinical_explanation(
    predicted_class: str,
    confidence: float,
    features: Optional[Dict[str, Any]] = None,
    probabilities: Optional[Dict[str, float]] = None,
    map_shown: Optional[bool] = None
) -> Dict[str, Any]:
    """
    Builds the explanation from the prediction and the output of extract_heatmap_features().

    For a Normal prediction the features are ignored: no region is described.
    map_shown says whether an attention map was computed at all (default: features were given).
    """
    name = get_base_diagnosis(predicted_class)
    conf_pct = round(confidence * 100.0, 1)
    if map_shown is None:
        map_shown = bool(features)
    if is_normal(predicted_class):
        features = None
    attention = attention_text(predicted_class, features, map_shown)

    runner_up = ""
    if probabilities:
        others = [(cls, p) for cls, p in probabilities.items() if get_base_diagnosis(cls) != name]
        if others:
            second, p = max(others, key=lambda x: x[1])
            if p >= 0.10:
                runner_up = f" Second most likely class: {clean_class_name(second)} ({p * 100:.1f}%)."

    if is_normal(predicted_class):
        patient_summary = (
            f"The model did not predict an abnormality on this image (model confidence {conf_pct}%). "
            f"This does not rule out disease. {DISCLAIMER}"
        )
    else:
        patient_summary = (
            f"The model's prediction for this image is {name} (model confidence {conf_pct}%). "
            f"The attention map shows what influenced the model, not where disease is. {DISCLAIMER}"
        )

    feature_list = [
        {"label": "Model prediction", "value": name},
        {"label": "Model confidence", "value": f"{conf_pct}%"},
    ]
    if features:
        feature_list += [
            {"label": "Attention location", "value": features["location"]},
            {"label": "Attention area", "value": features["attention_area_str"]},
            {"label": "Attention spread", "value": features["concentration"]},
        ]

    return {
        "primary_explanation": f"The model predicts {name} with {conf_pct}% model confidence. {attention}",
        "model_summary": f"Model output: {name} ({conf_pct}%).{runner_up} {DISCLAIMER}",
        "patient_summary": patient_summary,
        "next_step": "Have the full CT study reviewed by a qualified clinician. Do not act on this output alone.",
        "attention_text": attention,
        "location_note": LOCATION_NOTE if features else None,
        "disclaimer": DISCLAIMER,
        "feature_list": feature_list,
        "metadata": {
            "predicted_class": name,
            "full_class_name": clean_class_name(predicted_class),
            "confidence_score": confidence,
            "confidence_percentage": conf_pct
        }
    }
