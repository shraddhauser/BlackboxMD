import pytest

from reporting import DISCLAIMER, SECTION_TITLES, UNCERTAIN_TEXT, build_report


def study(modality, sid, findings=None, reason=None):
    fj = None
    if findings is not None:
        fj = {"study_id": sid, "patient_ref": "P1", "modality": modality, "model_version": "m",
              "findings": [{"id": f"{sid}-{i}", "code": c, "probability": p, "status": s,
                            "evidence": {"heatmap": None}} for i, (c, p, s) in enumerate(findings, start=1)]}
    return {"study_id": sid, "patient_ref": "P1", "modality": modality, "uploaded_utc": "2026-01-01T00:00:00+00:00",
            "findings_json": fj, "reason": reason}


def section(report, title):
    return next(s["lines"] for s in report["sections"] if s["title"] == title)


def make(*studies):
    return build_report("r" * 32, "P1", "2026-01-01T00:00:00+00:00", list(studies))


def test_fixed_sections_and_disclaimer():
    rep = make(study("CT", "a", [("adenocarcinoma", 0.95, "confident")]))
    assert [s["title"] for s in rep["sections"]] == SECTION_TITLES
    assert rep["text"].count(DISCLAIMER) == 2  # top and bottom
    assert "not a diagnosis" in rep["text"].lower()


def test_uncertain_findings_are_marked():
    rep = make(study("XRAY", "a", [("PNEUMONIA", 0.6, "uncertain"), ("NORMAL", 0.4, "uncertain")]))
    findings = section(rep, "Findings")
    assert sum(UNCERTAIN_TEXT in line for line in findings) == 2
    assert any(UNCERTAIN_TEXT in line for line in section(rep, "Impression"))
    assert any("refer to doctor" in line.lower() for line in section(rep, "Recommendation"))
    assert rep["uncertain_finding_ids"] == ["a-1", "a-2"]


def test_confident_findings_are_not_marked_uncertain():
    rep = make(study("CT", "a", [("adenocarcinoma", 0.95, "confident")]))
    assert UNCERTAIN_TEXT not in "\n".join(section(rep, "Findings"))
    assert rep["uncertain_finding_ids"] == []


def test_single_study_has_no_comparison():
    rep = make(study("CT", "a", [("normal", 0.9, "confident")]))
    assert section(rep, "Cross-scan comparison") == ["Only one analysed study; no cross-scan comparison is possible."]


def test_different_modalities_are_not_combined():
    rep = make(study("CT", "a", [("adenocarcinoma", 0.95, "confident")]),
               study("MRI", "b", [("DCM", 0.9, "confident")]))
    text = " ".join(section(rep, "Cross-scan comparison"))
    assert "do not combine them" in text and "Lung CT" in text and "Cardiac MRI" in text


@pytest.mark.parametrize("codes, word", [(["normal", "normal"], "same"), (["normal", "adenocarcinoma"], "different")])
def test_same_modality_comparison(codes, word):
    rep = make(*[study("CT", f"s{i}", [(c, 0.9, "confident")]) for i, c in enumerate(codes)])
    line = section(rep, "Cross-scan comparison")[0]
    assert word in line
    if word == "different":
        assert UNCERTAIN_TEXT in line


def test_normal_output_is_worded_as_model_scope_not_health():
    rep = make(study("CT", "a", [("normal", 0.97, "confident")]))
    impression = " ".join(section(rep, "Impression"))
    assert "nothing within its scope" in impression and "healthy" not in impression.lower()


def test_abnormal_output_asks_for_clinician_review():
    rep = make(study("MRI", "a", [("HCM", 0.92, "confident")]))
    assert any("qualified clinician" in line for line in section(rep, "Recommendation"))


def test_not_analysed_study_is_listed():
    rep = make(study("XRAY", "a", reason="XRAY model weights not found"))
    assert any("Not analysed: XRAY model weights not found" in line for line in section(rep, "Findings"))
    assert section(rep, "Cross-scan comparison") == ["No study could be analysed, so no comparison is possible."]
    assert rep["studies"][0]["status"] == "not_analysed"


def test_recommendation_always_ends_with_not_alone():
    for rep in (make(study("CT", "a", [("normal", 0.99, "confident")])), make()):
        assert section(rep, "Recommendation")[-1].startswith("Do not act on this report alone")
