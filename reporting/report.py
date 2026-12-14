"""Merge all studies of one patient into one report with a fixed template.

Sections, always in this order: Findings, Cross-scan comparison, Impression, Recommendation.
Every sentence comes from the templates below and only repeats values from the findings JSON; nothing is generated
freely. Findings with status "uncertain" are marked UNCERTAIN_TEXT.
"""

TEMPLATE_VERSION = "1"
SECTION_TITLES = ["Findings", "Cross-scan comparison", "Impression", "Recommendation"]
UNCERTAIN_TEXT = "uncertain, refer to doctor"
DISCLAIMER = (
    "DECISION SUPPORT ONLY - NOT A DIAGNOSIS. This report was generated automatically by research-prototype models "
    "that are not clinically validated. Probabilities are model outputs, not the chance of being right, and a high "
    "value can still be wrong. A qualified clinician must review the images and the full clinical picture before any "
    "decision."
)

NORMAL_CODES = {"NORMAL", "normal", "NOR"}
LABELS = {
    "PNEUMONIA": "Pneumonia",
    "NORMAL": "No pneumonia",
    "adenocarcinoma": "Adenocarcinoma",
    "large.cell.carcinoma": "Large cell carcinoma",
    "squamous.cell.carcinoma": "Squamous cell carcinoma",
    "normal": "No lung cancer type",
    "NOR": "Normal cardiac group",
    "MINF": "Previous myocardial infarction",
    "DCM": "Dilated cardiomyopathy",
    "HCM": "Hypertrophic cardiomyopathy",
    "RV": "Abnormal right ventricle",
}
MODALITY_NAMES = {"XRAY": "Chest X-ray", "CT": "Lung CT", "MRI": "Cardiac MRI"}
MODALITY_SCOPE = {
    "XRAY": "pneumonia vs normal on a chest X-ray",
    "CT": "three lung cancer types vs normal on one CT slice",
    "MRI": "five cardiac groups (ACDC) on one short-axis MRI slice",
}


def label(code: str) -> str:
    return LABELS.get(code, code)


def pct(p: float) -> str:
    """One decimal, and never 100.0%: a model output of 0.9996 is not certainty."""
    value = 100 * p
    if value >= 99.95:
        return ">99.9%"
    return f"{value:.1f}%"


def _top(fj: dict) -> dict:
    return fj["findings"][0]


def _findings_section(studies):
    lines = []
    for n, s in enumerate(studies, start=1):
        head = f"Study {n}: {MODALITY_NAMES.get(s['modality'], s['modality'])} (study {s['study_id']}, uploaded {s['uploaded_utc']})"
        lines.append(head)
        fj = s.get("findings_json")
        if fj is None:
            lines.append(f"  - Not analysed: {s.get('reason', 'unknown reason')}")
            continue
        for f in fj["findings"]:
            status = UNCERTAIN_TEXT if f["status"] == "uncertain" else "confident model output"
            heat = f"; heatmap: {f['evidence']['heatmap']}" if f["evidence"].get("heatmap") else ""
            lines.append(f"  - {label(f['code'])} ({f['code']}): probability {pct(f['probability'])}, {status}{heat}")
        lines.append(f"  - Model: {fj['model_version']}")
    return lines


def _comparison_section(analysed):
    if not analysed:
        return ["No study could be analysed, so no comparison is possible."]
    if len(analysed) == 1:
        return ["Only one analysed study; no cross-scan comparison is possible."]
    lines = []
    by_modality = {}
    for s in analysed:
        by_modality.setdefault(s["modality"], []).append(s)
    for modality, group in by_modality.items():
        if len(group) < 2:
            continue
        codes = [_top(s["findings_json"])["code"] for s in group]
        name = MODALITY_NAMES.get(modality, modality)
        if len(set(codes)) == 1:
            lines.append(f"{name}: all {len(group)} studies have the same top model output ({label(codes[0])}).")
        else:
            listed = ", ".join(f"study {i + 1}: {label(c)}" for i, c in enumerate(codes))
            lines.append(f"{name}: the {len(group)} studies have different top model outputs ({listed}); "
                         f"{UNCERTAIN_TEXT}.")
    if len(by_modality) > 1:
        scopes = "; ".join(f"{MODALITY_NAMES.get(m, m)}: {MODALITY_SCOPE.get(m, m)}" for m in by_modality)
        lines.append(f"Studies of different modalities answer different questions ({scopes}). The models do not "
                     "combine them, so their outputs are listed side by side and are not evidence for or against each "
                     "other.")
    return lines


def _impression_section(analysed, not_analysed):
    lines = []
    for s in analysed:
        top = _top(s["findings_json"])
        name = MODALITY_NAMES.get(s["modality"], s["modality"])
        if top["status"] == "uncertain":
            lines.append(f"{name}: {label(top['code'])} ({pct(top['probability'])}), {UNCERTAIN_TEXT}.")
        elif top["code"] in NORMAL_CODES:
            lines.append(f"{name}: the model found nothing within its scope ({MODALITY_SCOPE.get(s['modality'], '')}); "
                         f"top output {label(top['code'])} ({pct(top['probability'])}).")
        else:
            lines.append(f"{name}: model output suggests {label(top['code'])} ({pct(top['probability'])}).")
    if not_analysed:
        lines.append(f"{len(not_analysed)} study(ies) could not be analysed by a model.")
    if not lines:
        lines.append("No model output is available.")
    return lines


def _recommendation_section(analysed, not_analysed):
    lines = []
    all_findings = [f for s in analysed for f in s["findings_json"]["findings"]]
    if any(f["status"] == "uncertain" for f in all_findings):
        lines.append("Refer every finding marked 'uncertain, refer to doctor' to a doctor for review.")
    if any(_top(s["findings_json"])["code"] not in NORMAL_CODES for s in analysed):
        lines.append("Have a qualified clinician review the abnormal model outputs together with the images and the "
                     "clinical information.")
    if not_analysed:
        lines.append("Review the studies that were not analysed without model support.")
    lines.append("Do not act on this report alone; it is decision support, not a diagnosis.")
    return lines


def build_report(report_id: str, patient_ref: str, created_utc: str, studies: list) -> dict:
    """studies: study metadata dicts, each with "findings_json" (or None) and, if not analysed, "reason"."""
    analysed = [s for s in studies if s.get("findings_json")]
    not_analysed = [s for s in studies if not s.get("findings_json")]
    sections = {
        "Findings": _findings_section(studies),
        "Cross-scan comparison": _comparison_section(analysed),
        "Impression": _impression_section(analysed, not_analysed),
        "Recommendation": _recommendation_section(analysed, not_analysed),
    }
    report = {
        "report_id": report_id,
        "patient_ref": patient_ref,
        "created_utc": created_utc,
        "template_version": TEMPLATE_VERSION,
        "disclaimer": DISCLAIMER,
        "sections": [{"title": t, "lines": sections[t]} for t in SECTION_TITLES],
        "studies": [s["findings_json"] if s.get("findings_json") else
                    {"study_id": s["study_id"], "patient_ref": s["patient_ref"], "modality": s["modality"],
                     "status": "not_analysed", "reason": s.get("reason")} for s in studies],
        "uncertain_finding_ids": [f["id"] for s in analysed for f in s["findings_json"]["findings"]
                                  if f["status"] == "uncertain"],
    }
    report["text"] = render_text(report)
    return report


def render_text(report: dict) -> str:
    out = [
        "BLACKBOXMD MULTIMODAL - DECISION SUPPORT REPORT",
        f"Patient reference: {report['patient_ref']}",
        f"Report: {report['report_id']}   Created (UTC): {report['created_utc']}   Template v{report['template_version']}",
        "",
        report["disclaimer"],
    ]
    for n, section in enumerate(report["sections"], start=1):
        out += ["", f"{n}. {section['title'].upper()}"]
        out += [line if line.startswith("  ") or line.startswith("Study ") else f"- {line}"
                for line in section["lines"]]
    out += ["", report["disclaimer"]]
    return "\n".join(out) + "\n"
