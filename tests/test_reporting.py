import pytest

from reporting import DISCLAIMER, SECTION_TITLES, UNCERTAIN_TEXT, build_report
from reporting.report import GROWTH_NOTE, SHAP_NOTE


def study(modality, sid, findings=None, reason=None, scan_date=None, seq=0):
    """findings: [(code, probability, status)]; the first one gets a heatmap and an upper-left location."""
    fj = None
    if findings is not None:
        fj = {"study_id": sid, "patient_ref": "P1", "modality": modality, "model_version": "m",
              "findings": [{"id": f"{sid}-{i}", "code": c, "probability": p, "status": s,
                            "evidence": {"heatmap": f"/studies/{sid}/heatmap.png" if i == 1 else None,
                                         "location": {"region": "upper left", "area_percent": 12.5,
                                                      "centre_xy": [0.2, 0.2]} if i == 1 else None}}
                           for i, (c, p, s) in enumerate(findings, start=1)]}
    return {"study_id": sid, "patient_ref": "P1", "modality": modality, "uploaded_utc": "2026-01-01T00:00:00+00:00",
            "upload_seq": seq, "scan_date": scan_date, "findings_json": fj, "reason": reason}


def section(report, title):
    return next(s["lines"] for s in report["sections"] if s["title"] == title)


def joined(report, title):
    return " ".join(section(report, title))


def make(*studies):
    return build_report("r" * 32, "P1", "2026-01-01T00:00:00+00:00", list(studies))


POS = ("adenocarcinoma", 0.95, "positive")
NEG = ("normal", 0.9, "negative")


def test_six_fixed_sections_and_disclaimer():
    rep = make(study("CT", "a", [POS]))
    assert [s["title"] for s in rep["sections"]] == SECTION_TITLES
    assert SECTION_TITLES == ["Patient and study information", "Findings", "Cross-scan comparison", "Impression",
                              "Recommendation", "Explainability"]
    assert rep["text"].count(DISCLAIMER) == 2  # top and bottom
    assert "not a diagnosis" in rep["text"].lower()


def test_patient_and_study_information():
    rep = make(study("CT", "a", [POS], scan_date="2025-05-01"))
    row = rep["study_rows"][0]
    assert row["study_id"] == "a" and row["modality_name"] == "Lung CT" and row["scan_date"] == "2025-05-01"
    assert "Patient ID: P1" in joined(rep, "Patient and study information")


def test_finding_rows_have_location_probability_status():
    rep = make(study("CT", "a", [POS]))
    row = rep["finding_rows"][0]
    assert row["abnormality"] == "Adenocarcinoma" and row["probability_text"] == "95.0%"
    assert row["status_text"] == "Positive" and row["location_text"].startswith("upper left of the image")
    assert row["heatmap"] == "/studies/a/heatmap.png"


def test_negative_finding_has_no_abnormality_location():
    row = make(study("CT", "a", [NEG]))["finding_rows"][0]
    assert row["status_text"] == "Negative" and row["location_text"].startswith("not applicable")


def test_uncertain_findings_are_marked():
    rep = make(study("XRAY", "a", [("PNEUMONIA", 0.6, "uncertain"), ("NORMAL", 0.4, "uncertain")]))
    assert sum(UNCERTAIN_TEXT in line for line in section(rep, "Findings")) == 2
    assert UNCERTAIN_TEXT in joined(rep, "Impression")
    assert "Doctor review required" in joined(rep, "Recommendation")
    assert rep["uncertain_finding_ids"] == ["a-1", "a-2"]


def test_confident_findings_are_not_marked_uncertain():
    rep = make(study("CT", "a", [POS]))
    assert UNCERTAIN_TEXT not in joined(rep, "Findings")
    assert rep["uncertain_finding_ids"] == []


def test_single_study_has_no_comparison():
    rep = make(study("CT", "a", [NEG]))
    assert section(rep, "Cross-scan comparison")[-1] == "Only one analysed study; no cross-scan comparison is possible."
    assert rep["history_rows"][0]["change"] == "Baseline"


@pytest.mark.parametrize("first, second, change", [
    (NEG, POS, "New"),
    (POS, POS, "Stable"),
    (NEG, NEG, "Stable"),
    (POS, NEG, "Not seen now"),
    (POS, ("squamous.cell.carcinoma", 0.9, "positive"), "Changed"),
    (POS, ("adenocarcinoma", 0.6, "uncertain"), "Not compared"),
])
def test_changes_over_time(first, second, change):
    rep = make(study("CT", "b", [second], scan_date="2025-06-01"), study("CT", "a", [first], scan_date="2025-01-01"))
    assert [c["change"] for c in rep["changes"]] == [change]
    assert rep["changes"][0]["from_n"] == 1 and rep["study_rows"][0]["study_id"] == "a"  # ordered by scan date
    assert GROWTH_NOTE in section(rep, "Cross-scan comparison")


def test_same_day_disagreement_is_conflicting_and_referred():
    rep = make(study("CT", "a", [POS], scan_date="2025-01-01"), study("CT", "b", [NEG], scan_date="2025-01-01", seq=1))
    assert rep["changes"][0]["change"] == "Conflicting"
    assert "conflicting comparison" in joined(rep, "Recommendation")


def test_undated_studies_are_ordered_by_upload_and_say_so():
    rep = make(study("CT", "b", [POS], seq=2), study("CT", "a", [NEG], seq=1))
    assert rep["changes"][0]["change"] == "New"
    assert "ordered by upload time" in joined(rep, "Cross-scan comparison")


def test_different_modalities_agreement_without_fusion():
    rep = make(study("CT", "a", [POS]), study("MRI", "b", [("NOR", 0.9, "negative")]))
    text = joined(rep, "Cross-scan comparison")
    assert "results differ" in text and "not a contradiction" in text and "no fusion model" in text


def test_impression_lists_most_relevant_and_overall():
    rep = make(study("CT", "a", [POS]), study("XRAY", "b", [("PNEUMONIA", 0.99, "positive")]))
    text = joined(rep, "Impression")
    assert text.index("Pneumonia on Chest X-ray") < text.index("Adenocarcinoma on Lung CT")  # higher probability first
    assert "Overall impression (model-based, not a diagnosis)" in text


def test_normal_output_is_worded_as_model_scope_not_health():
    text = joined(make(study("CT", "a", [("normal", 0.97, "negative")])), "Impression")
    assert "nothing found within the model's scope" in text and "healthy" not in text.lower()
    assert "does not rule out disease" in text


def test_abnormal_output_suggests_specialist_review():
    text = joined(make(study("MRI", "a", [("HCM", 0.92, "positive")])), "Recommendation")
    assert "qualified clinician" in text and "specialist review: suggested for study 1" in text


def test_explainability_has_heatmap_region_and_shap_note():
    rep = make(study("CT", "a", [POS]))
    row = rep["explainability_rows"][0]
    assert row["heatmap"] == "/studies/a/heatmap.png" and row["region_text"].startswith("upper left")
    assert SHAP_NOTE in section(rep, "Explainability")


def test_not_analysed_study_is_listed():
    rep = make(study("XRAY", "a", reason="XRAY model weights not found"))
    assert any("not analysed - XRAY model weights not found" in line for line in section(rep, "Findings"))
    assert section(rep, "Cross-scan comparison")[-1] == "No study could be analysed, so no comparison is possible."
    assert rep["history_rows"][0]["status"] == "not_analysed" and rep["ai_rows"] == []
    assert rep["studies"][0]["status"] == "not_analysed"


def test_recommendation_always_ends_with_not_alone():
    for rep in (make(study("CT", "a", [NEG])), make()):
        assert section(rep, "Recommendation")[-1].startswith("Do not act on this report alone")


def test_ai_rows_explain_finding_and_model():
    rep = make(study("CT", "a", [POS]))
    r = rep["ai_rows"][0]
    assert r["result"] == "Adenocarcinoma" and r["scores"][0]["probability"] >= r["scores"][-1]["probability"]
    assert r["about"] and r["how"] and r["reliability"]
    assert "81.8%" in " ".join(r["reliability"]) or "held-out test slices" in " ".join(r["reliability"])
    assert any("how the AI reached it" in line for line in section(rep, "Explainability"))


def test_history_table_tracks_changes_over_time():
    rep = make(study("CT", "a", [NEG], scan_date="2025-01-01"), study("CT", "b", [POS], scan_date="2025-06-01"))
    h = rep["history_rows"]
    assert [x["date"] for x in h] == ["2025-01-01", "2025-06-01"]
    assert h[0]["change"] == "Baseline" and h[1]["change"] == "New"
