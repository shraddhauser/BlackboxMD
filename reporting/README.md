# Reporting

`reporting/report.py` merges all studies of one patient into one report with a fixed template (version 2). Every
sentence comes from a template and only repeats values from the findings JSON and the study details; no text is
generated freely. Studies are numbered by scan date (upload order when no date was given), earliest first.

Sections, always in this order:

| # | Section | Content |
|---|---|---|
| 1 | Patient and study information | Patient ID (pseudonym), and per study: study ID, scan date (entered, from DICOM, or "not given"), modality, input type, model version, analysed or why not |
| 2 | Findings | Per finding: abnormality, location (Grad-CAM region), probability, status **Positive / Negative / Uncertain**, heatmap link |
| 3 | Cross-scan comparison | Same modality, in date order: **New**, **Stable**, **Changed**, **Not seen now**, **Agree** / **Conflicting** (same scan date), **Not compared** (uncertain). **Grown is not assessed**: the models classify images and do not measure size, and the report says so. Across modalities: agreement or difference, and a note that the models answer different questions and are not fused |
| 4 | Impression | Consolidated counts, most relevant abnormalities (positives by probability), overall model-based impression, one line per study |
| 5 | Recommendation | Clinician review of abnormal outputs, whether specialist review is suggested (the clinician decides), doctor review for uncertain or conflicting results, studies without model support, and always "Do not act on this report alone" |
| 6 | Explainability | Grad-CAM heatmap and highlighted region per study, the method, what a heatmap does and does not show, and **SHAP: not applicable** (no clinical-history model exists) |

* Uncertain findings (below 0.80, or not the top class) are marked **"uncertain, refer to doctor"**.
* A "normal" top output is worded as "nothing found within the model's scope", never as "healthy".
* Probabilities are shown with one decimal and never as 100%.
* The note *"DECISION SUPPORT ONLY - NOT A DIAGNOSIS"* is at the top and bottom of every report.

`build_report(...)` returns JSON with `sections` (title + lines), structured `study_rows`, `finding_rows`,
`changes` and `explainability_rows` (used by the web app's PDF form), `studies` (the findings JSONs),
`uncertain_finding_ids`, `disclaimer` and `text` (the plain-text rendering, also at `GET /reports/{id}?format=text`).

The web app (`frontend/src/lib/report.js`) lays the same report out as a PDF form: BlackboxMD header, navy section
bars and label/value boxes in the site colours, the original image next to its Grad-CAM, and a doctor-review block.
