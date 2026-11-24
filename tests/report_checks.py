"""Shared checks on report text, used by the unit and API tests."""

import re

from xai.nlp_explainer import LOCATION_NOTE

# Words that would claim anatomy or a finding. The one allowed mention is LOCATION_NOTE.
ANATOMY = re.compile(
    r"\b(upper|lower|lobes?|hil(ar|um)|mediastin\w*|lungs?|lesions?|parenchyma\w*|patient'?s? (left|right)|"
    r"(left|right) lung|anterior|posterior|findings? (consistent|of))\b", re.I)
REGION = re.compile(r"\b(region|quadrant|left|right|top|bottom|center|centred|upper|lower|location|area|spread)\b", re.I)
ACTIVATION = re.compile(r"\b(high|activat\w*|intensity)\b", re.I)
QUADRANT = re.compile(r"image (?:(?:top|bottom)-(?:left|right) quadrant|center|(?:top|bottom|left|right)\b(?!-))")


def strings(value):
    """Every string in a nested response, without embedded images."""
    if isinstance(value, dict):
        for key, v in value.items():
            # fixed captions of the XAI methods, the same for every image
            if key not in {"method", "description", "source"}:
                yield from strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from strings(v)
    elif isinstance(value, str) and not value.startswith("data:image"):
        yield value


def all_text(value):
    return "\n".join(strings(value))


def assert_no_anatomy(text):
    assert ANATOMY.search(text.replace(LOCATION_NOTE, "")) is None, text


def assert_no_region_or_activation(text):
    assert REGION.search(text) is None, text
    assert ACTIVATION.search(text) is None, text


def assert_summary_matches_features(nlp, features):
    """The sentences and the feature list must state the same values, and nothing else."""
    listed = {f["label"]: f["value"] for f in nlp["feature_list"]}
    text = nlp["primary_explanation"]
    assert listed["Model prediction"] in text
    assert listed["Model confidence"] in text
    assert listed["Model confidence"] in nlp["model_summary"]
    # any "x.y% model confidence" anywhere is the listed one
    assert set(re.findall(r"([\d.]+%) model confidence|model confidence ([\d.]+%)", all_text(nlp))) <= {
        (listed["Model confidence"], ""), ("", listed["Model confidence"])}

    mentioned = set(QUADRANT.findall(all_text(nlp)))
    if features:
        assert listed["Attention location"] == features["location"]
        assert listed["Attention area"] == features["attention_area_str"]
        assert listed["Attention spread"] == features["concentration"]
        assert mentioned == {features["location"]}
        assert features["attention_area_str"] in text
        assert features["concentration"].lower() in text
    else:
        assert set(listed) == {"Model prediction", "Model confidence"}
        assert mentioned == set()
        assert "% of the image" not in all_text(nlp)
