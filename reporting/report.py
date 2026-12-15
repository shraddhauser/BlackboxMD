"""Merge all studies of one patient into one report with a fixed template.

Sections, always in this order:
    1 Patient and study information, 2 Findings, 3 Cross-scan comparison, 4 Impression, 5 Recommendation,
    6 Explainability
Every sentence comes from the templates below and only repeats values from the findings JSON and the study
metadata; nothing is generated freely. Findings with status "uncertain" are marked UNCERTAIN_TEXT.

The report carries both plain lines per section (for the text version) and structured rows (study_rows,
finding_rows, changes, explainability_rows, ai_rows, history_rows) that the web app lays out as a form.
Background text on each finding and model (what the disease is, how the model works, how reliable it was on test data)
comes from reporting/knowledge.py and the models' metrics.json, never from the patient.
"""

from reporting.knowledge import DISEASE_INFO, how_it_works, reliability

TEMPLATE_VERSION = "3"
SECTION_TITLES = ["Patient and study information", "Findings", "Cross-scan comparison", "Impression",
                  "Recommendation", "Explainability"]
UNCERTAIN_TEXT = "uncertain, refer to doctor"
DISCLAIMER = (
    "DECISION SUPPORT ONLY - NOT A DIAGNOSIS. This report was generated automatically by research-prototype models "
    "that are not clinically validated. Probabilities are model outputs, not the chance of being right, and a high "
    "value can still be wrong. A qualified clinician must review the images and the full clinical picture before any "
    "decision."
)
GROWTH_NOTE = ("Growth ('Grown') is not assessed: the models classify whole images and do not measure lesion size, "
               "so a change in size cannot be reported.")
NO_FUSION_NOTE = "The models do not combine modalities (there is no fusion model); each study is read on its own."
HEATMAP_NOTE = ("Highlighted regions show where the model's score was most influenced. They are not a lesion outline "
                "and do not prove a medical cause. Image left/right is not necessarily the patient's left/right.")
SHAP_NOTE = ("SHAP (clinical history): not applicable. No clinical-history model is used; the models see only the "
             "image.")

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
MODALITY_NAMES = {"XRAY": "Chest X-ray", "CT": "Lung CT", "MRI": "Cardiac MRI", "ULTRASOUND": "Lung ultrasound"}
MODALITY_SCOPE = {
    "XRAY": "pneumonia vs normal on a chest X-ray",
    "CT": "three lung cancer types vs normal on one CT slice",
    "MRI": "five cardiac groups (ACDC) on one short-axis MRI slice",
    "ULTRASOUND": "no model yet (in development)",
}
STATUS_TEXT = {"positive": "Positive", "negative": "Negative", "uncertain": "Uncertain, refer to doctor"}


def label(code: str) -> str:
    return LABELS.get(code, code)


def modality_name(modality: str) -> str:
    return MODALITY_NAMES.get(modality, modality)


def pct(p: float) -> str:
    """One decimal, and never 100.0%: a model output of 0.9996 is not certainty."""
    value = 100 * p
    if value >= 99.95:
        return ">99.9%"
    return f"{value:.1f}%"


def region_text(location) -> str:
    if not location:
        return "not available"
    return f"{location['region']} of the image (about {location['area_percent']:g}% of the image highlighted)"


def _top(fj: dict) -> dict:
    return fj["findings"][0]


def _date_of(s: dict) -> str:
    return s.get("scan_date") or (s.get("uploaded_utc") or "")[:10]


def _chronological(studies):
    return sorted(studies, key=lambda s: (_date_of(s), s.get("upload_seq", 0), s.get("uploaded_utc", ""),
                                          s["study_id"]))


def _study_rows(studies, numbers):
    rows = []
    for s in studies:
        fj = s.get("findings_json")
        rows.append({
            "n": numbers[s["study_id"]],
            "study_id": s["study_id"],
            "modality": s["modality"],
            "modality_name": modality_name(s["modality"]),
            "scan_date": s.get("scan_date"),
            "scan_date_text": (f"{s['scan_date']} ({s.get('scan_date_source') or 'entered'})" if s.get("scan_date")
                               else f"not given (uploaded {(s.get('uploaded_utc') or '')[:10]})"),
            "uploaded_utc": s.get("uploaded_utc"),
            "source": s.get("source") or "image file",
            "model_version": fj["model_version"] if fj else None,
            "analysis": "analysed" if fj else f"not analysed: {s.get('reason') or 'unknown reason'}",
        })
    return rows


def _finding_rows(analysed, numbers):
    rows = []
    for s in analysed:
        for f in s["findings_json"]["findings"]:
            is_top = f is _top(s["findings_json"])
            loc = f["evidence"].get("location")
            if f["status"] == "negative":
                where = "not applicable (no abnormality found by the model)"
            elif is_top and loc:
                where = region_text(loc)
            else:
                where = "not available (no heatmap for this alternative)"
            rows.append({
                "n": numbers[s["study_id"]],
                "study_id": s["study_id"],
                "finding_id": f["id"],
                "modality_name": modality_name(s["modality"]),
                "code": f["code"],
                "abnormality": label(f["code"]),
                "is_top": is_top,
                "location_text": where,
                "probability": f["probability"],
                "probability_text": pct(f["probability"]),
                "status": f["status"],
                "status_text": STATUS_TEXT.get(f["status"], f["status"]),
                "heatmap": f["evidence"].get("heatmap"),
            })
    return rows


def _change(prev, cur):
    """Compare two studies of one modality, earlier first. Returns (change, detail)."""
    a, b = _top(prev["findings_json"]), _top(cur["findings_json"])
    if "uncertain" in (a["status"], b["status"]):
        return "Not compared", f"one of the two results is uncertain ({UNCERTAIN_TEXT})"
    same_day = prev.get("scan_date") and prev.get("scan_date") == cur.get("scan_date")
    if same_day:
        if a["code"] == b["code"]:
            return "Agree", f"same scan date, same result ({label(b['code'])})"
        return "Conflicting", (f"same scan date but different results ({label(a['code'])} vs {label(b['code'])}); "
                               f"{UNCERTAIN_TEXT}")
    if a["status"] == "negative" and b["status"] == "positive":
        return "New", f"{label(b['code'])} now, not in the earlier study"
    if a["status"] == "positive" and b["status"] == "positive":
        if a["code"] == b["code"]:
            return "Stable", f"{label(b['code'])} in both studies (size not measured)"
        return "Changed", f"{label(a['code'])} earlier, {label(b['code'])} now"
    if a["status"] == "positive" and b["status"] == "negative":
        return "Not seen now", f"{label(a['code'])} earlier, not found by the model now"
    return "Stable", "no abnormal model output in either study"


def _ai_rows(analysed, numbers):
    """Per analysed study: what the AI found (all class scores), background on that finding, how the model reached
    it and how reliable the model was on held-out data."""
    rows = []
    for s in analysed:
        top = _top(s["findings_json"])
        probs = s.get("probabilities") or {f["code"]: f["probability"] for f in s["findings_json"]["findings"]}
        rel, rel_source = reliability(s["modality"], top["code"])
        info = DISEASE_INFO.get(top["code"], {})
        loc = top["evidence"].get("location")
        rows.append({
            "n": numbers[s["study_id"]], "study_id": s["study_id"], "modality": s["modality"],
            "modality_name": modality_name(s["modality"]), "scan_date": _date_of(s),
            "code": top["code"], "result": label(top["code"]), "probability": top["probability"],
            "probability_text": pct(top["probability"]), "status": top["status"],
            "status_text": STATUS_TEXT.get(top["status"], top["status"]),
            "scope": MODALITY_SCOPE.get(s["modality"], ""),
            "scores": [{"code": c, "label": label(c), "probability": p, "text": pct(p)}
                       for c, p in sorted(probs.items(), key=lambda cp: -cp[1])],
            "region_text": region_text(loc) if top["status"] != "negative" else
            "not applicable (no abnormality found by the model)",
            "about": info.get("about"), "imaging": info.get("imaging"), "next": info.get("next"),
            "how": how_it_works(s["modality"]), "reliability": rel, "reliability_source": rel_source,
            "model_version": s["findings_json"]["model_version"],
        })
    return rows


def _history_rows(ordered, numbers, changes):
    """Every study of the patient, oldest first, with its result and the change from the previous study of the
    same modality."""
    change_to = {c["to_n"]: c for c in changes}
    seen, rows = set(), []
    for s in ordered:
        n, fj = numbers[s["study_id"]], s.get("findings_json")
        if not fj:
            rows.append({"n": n, "date": _date_of(s), "modality_name": modality_name(s["modality"]),
                         "result": "not analysed", "probability_text": "-", "status": "not_analysed",
                         "status_text": "Not analysed", "change": "-", "detail": s.get("reason") or ""})
            continue
        top = _top(fj)
        c = change_to.get(n)
        first = s["modality"] not in seen
        seen.add(s["modality"])
        rows.append({"n": n, "date": _date_of(s), "modality_name": modality_name(s["modality"]),
                     "result": label(top["code"]), "probability_text": pct(top["probability"]),
                     "status": top["status"], "status_text": STATUS_TEXT.get(top["status"], top["status"]),
                     "change": c["change"] if c else ("Baseline" if first else "-"),
                     "detail": c["detail"] if c else ("first analysed study of this type" if first else "")})
    return rows


def _comparison(analysed, numbers):
    changes, lines = [], []
    if not analysed:
        return changes, ["No study could be analysed, so no comparison is possible."]
    if len(analysed) == 1:
        return changes, ["Only one analysed study; no cross-scan comparison is possible."]
    by_modality = {}
    for s in analysed:
        by_modality.setdefault(s["modality"], []).append(s)
    for modality, group in by_modality.items():
        if len(group) < 2:
            continue
        undated = any(not s.get("scan_date") for s in group)
        for prev, cur in zip(group, group[1:]):
            change, detail = _change(prev, cur)
            changes.append({"modality_name": modality_name(modality), "from_n": numbers[prev["study_id"]],
                            "to_n": numbers[cur["study_id"]], "change": change, "detail": detail})
            lines.append(f"{modality_name(modality)}, study {numbers[prev['study_id']]} -> study "
                         f"{numbers[cur['study_id']]}: {change} - {detail}.")
        if undated:
            lines.append(f"{modality_name(modality)}: some studies have no scan date, so they are ordered by upload "
                         "time.")
    if changes:
        lines.append(GROWTH_NOTE)
    if len(by_modality) > 1:
        tops = {m: [_top(s["findings_json"]) for s in g] for m, g in by_modality.items()}
        pos = [m for m, t in tops.items() if any(f["status"] == "positive" for f in t)]
        neg = [m for m, t in tops.items() if all(f["status"] == "negative" for f in t)]

        def names(ms):
            return ", ".join(modality_name(m) for m in ms)

        if len(pos) == len(by_modality):
            lines.append(f"Across modalities: abnormal model output on every modality ({names(pos)}).")
        elif len(neg) == len(by_modality):
            lines.append(f"Across modalities: no abnormal model output on any modality ({names(neg)}).")
        elif pos and neg:
            lines.append(f"Across modalities: results differ - abnormal model output on {names(pos)}; none on "
                         f"{names(neg)}.")
        else:
            lines.append("Across modalities: at least one modality has only uncertain results, so agreement cannot "
                         "be judged.")
        scopes = "; ".join(f"{modality_name(m)}: {MODALITY_SCOPE.get(m, m)}" for m in by_modality)
        lines.append(f"The modalities answer different questions ({scopes}), so different results are not a "
                     f"contradiction. {NO_FUSION_NOTE}")
    return changes, lines


def _impression(analysed, not_analysed, numbers):
    tops = [(s, _top(s["findings_json"])) for s in analysed]
    counts = {k: sum(t["status"] == k for _, t in tops) for k in ("positive", "negative", "uncertain")}
    lines = [f"Consolidated summary: {len(analysed) + len(not_analysed)} study(ies); {counts['positive']} positive, "
             f"{counts['negative']} negative, {counts['uncertain']} uncertain, {len(not_analysed)} not analysed."]
    positives = sorted(((s, t) for s, t in tops if t["status"] == "positive"), key=lambda st: -st[1]["probability"])
    if positives:
        listed = "; ".join(f"{label(t['code'])} on {modality_name(s['modality'])} (study {numbers[s['study_id']]}, "
                           f"{pct(t['probability'])})" for s, t in positives)
        lines.append(f"Most relevant abnormalities: {listed}.")
    else:
        lines.append("Most relevant abnormalities: none reported by the models.")
    if positives:
        overall = "abnormal model output that needs clinician review."
    elif counts["uncertain"]:
        overall = f"inconclusive - only uncertain or normal model outputs ({UNCERTAIN_TEXT})."
    elif analysed:
        overall = ("no abnormal model output within the models' scope. This does not rule out disease outside that "
                   "scope.")
    else:
        overall = "no model output is available."
    lines.append(f"Overall impression (model-based, not a diagnosis): {overall}")
    for s, t in tops:
        name, n = modality_name(s["modality"]), numbers[s["study_id"]]
        if t["status"] == "uncertain":
            lines.append(f"Study {n}, {name}: {label(t['code'])} ({pct(t['probability'])}), {UNCERTAIN_TEXT}.")
        elif t["status"] == "negative":
            lines.append(f"Study {n}, {name}: nothing found within the model's scope "
                         f"({MODALITY_SCOPE.get(s['modality'], '')}); {label(t['code'])} ({pct(t['probability'])}).")
        else:
            lines.append(f"Study {n}, {name}: model output suggests {label(t['code'])} ({pct(t['probability'])}).")
    return lines


def _recommendation(analysed, not_analysed, changes, numbers):
    lines = []
    tops = [(s, _top(s["findings_json"])) for s in analysed]
    positives = [(s, t) for s, t in tops if t["status"] == "positive"]
    uncertain = [f for s in analysed for f in s["findings_json"]["findings"] if f["status"] == "uncertain"]
    conflicting = [c for c in changes if c["change"] == "Conflicting"]
    if positives:
        lines.append("Next step: a qualified clinician reviews the abnormal model outputs together with the images "
                     "and the clinical information.")
        studies = ", ".join(f"study {numbers[s['study_id']]} ({modality_name(s['modality'])})" for s, _ in positives)
        lines.append(f"Further investigation or specialist review: suggested for {studies}; the clinician decides.")
    else:
        lines.append("Further investigation or specialist review: not prompted by the models; routine clinical "
                     "judgement applies.")
    if uncertain or conflicting:
        what = []
        if uncertain:
            what.append(f"{len(uncertain)} uncertain finding(s)")
        if conflicting:
            what.append(f"{len(conflicting)} conflicting comparison(s)")
        lines.append(f"Doctor review required: {' and '.join(what)} marked '{UNCERTAIN_TEXT}'.")
    for s in not_analysed:
        lines.append(f"Study {numbers[s['study_id']]} ({modality_name(s['modality'])}) was not analysed "
                     f"({s.get('reason') or 'unknown reason'}); review it without model support.")
    lines.append("Do not act on this report alone; it is decision support, not a diagnosis.")
    return lines


def _explainability(analysed, numbers):
    rows, lines = [], []
    for s in analysed:
        top = _top(s["findings_json"])
        loc = top["evidence"].get("location")
        rows.append({"n": numbers[s["study_id"]], "study_id": s["study_id"],
                     "modality_name": modality_name(s["modality"]), "explains": label(top["code"]),
                     "heatmap": top["evidence"].get("heatmap"), "region_text": region_text(loc),
                     "method": "Grad-CAM on the model's last convolutional block"})
        heat = top["evidence"].get("heatmap") or "no heatmap"
        lines.append(f"Study {numbers[s['study_id']]}, {modality_name(s['modality'])}: Grad-CAM for "
                     f"'{label(top['code'])}' ({heat}); strongest in the {region_text(loc)}.")
    if not rows:
        lines.append("No heatmap: no study was analysed by a model.")
    lines += [HEATMAP_NOTE, SHAP_NOTE]
    return rows, lines


def build_report(report_id: str, patient_ref: str, created_utc: str, studies: list) -> dict:
    """studies: study metadata dicts, each with "findings_json" (or None) and, if not analysed, "reason".

    Studies are numbered in scan-date order (upload order when no date was given), earliest first.
    """
    ordered = _chronological(studies)
    numbers = {s["study_id"]: n for n, s in enumerate(ordered, start=1)}
    analysed = [s for s in ordered if s.get("findings_json")]
    not_analysed = [s for s in ordered if not s.get("findings_json")]

    study_rows = _study_rows(ordered, numbers)
    finding_rows = _finding_rows(analysed, numbers)
    changes, comparison_lines = _comparison(analysed, numbers)
    explain_rows, explain_lines = _explainability(analysed, numbers)
    ai_rows = _ai_rows(analysed, numbers)
    history_rows = _history_rows(ordered, numbers, changes)

    info_lines = [f"Patient ID: {patient_ref}"]
    for r in study_rows:
        info_lines.append(f"Study {r['n']}: {r['modality_name']} | study ID {r['study_id']} | scan date "
                          f"{r['scan_date_text']} | {r['source']} | {r['analysis']}"
                          + (f" | model {r['model_version']}" if r["model_version"] else ""))
    finding_lines = []
    for r in finding_rows:
        heat = f"; heatmap: {r['heatmap']}" if r["heatmap"] else ""
        finding_lines.append(f"Study {r['n']}, {r['modality_name']}: {r['abnormality']} ({r['code']}) | probability "
                             f"{r['probability_text']} | status: {UNCERTAIN_TEXT if r['status'] == 'uncertain' else r['status_text']} | location: "
                             f"{r['location_text']}{heat}")
    for r in ai_rows:
        finding_lines.append(f"Study {r['n']}, all scores: " + ", ".join(f"{x['label']} {x['text']}" for x in r["scores"]))
        if r["about"]:
            finding_lines.append(f"Study {r['n']}, about {r['result']}: {r['about']} {r['imaging']} {r['next']}")
    for s in not_analysed:
        finding_lines.append(f"Study {numbers[s['study_id']]}, {modality_name(s['modality'])}: not analysed - "
                             f"{s.get('reason') or 'unknown reason'}")

    sections = {
        "Patient and study information": info_lines,
        "Findings": finding_lines,
        "Cross-scan comparison": [f"History, study {h['n']} ({h['date']}, {h['modality_name']}): {h['result']} "
                                  f"{h['probability_text']}, {h['status_text']}; change: {h['change']}"
                                  for h in history_rows] + comparison_lines,
        "Impression": _impression(analysed, not_analysed, numbers),
        "Recommendation": _recommendation(analysed, not_analysed, changes, numbers),
        "Explainability": [f"Study {r['n']}, how the AI reached it: " + " ".join(r["how"]) for r in ai_rows]
        + [f"Study {r['n']}, model reliability: " + " ".join(r["reliability"])
           + (f" (source: {r['reliability_source']})" if r["reliability_source"] else "") for r in ai_rows]
        + explain_lines,
    }
    report = {
        "report_id": report_id,
        "patient_ref": patient_ref,
        "created_utc": created_utc,
        "template_version": TEMPLATE_VERSION,
        "disclaimer": DISCLAIMER,
        "sections": [{"title": t, "lines": sections[t]} for t in SECTION_TITLES],
        "study_rows": study_rows,
        "finding_rows": finding_rows,
        "changes": changes,
        "explainability_rows": explain_rows,
        "ai_rows": ai_rows,
        "history_rows": history_rows,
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
        f"Patient ID: {report['patient_ref']}",
        f"Report: {report['report_id']}   Created (UTC): {report['created_utc']}   Template v{report['template_version']}",
        "",
        report["disclaimer"],
    ]
    for n, section in enumerate(report["sections"], start=1):
        out += ["", f"{n}. {section['title'].upper()}"]
        out += [f"- {line}" for line in section["lines"]]
    out += ["", report["disclaimer"]]
    return "\n".join(out) + "\n"
