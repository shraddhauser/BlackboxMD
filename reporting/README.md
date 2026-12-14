# Reporting

`reporting/report.py` merges all studies of one patient into one report with a fixed template (version 1). Every
sentence comes from a template and only repeats values from the findings JSON; no text is generated freely.

Sections, always in this order:

| Section | Content |
|---|---|
| Findings | Each study: every finding with its probability and status, the heatmap link and the model version; or why it was not analysed |
| Cross-scan comparison | One study: no comparison. Same modality: whether the top outputs agree (if not: "uncertain, refer to doctor"). Different modalities: a statement that they answer different questions and are not combined |
| Impression | One line per study: the top output, worded as model output |
| Recommendation | Refer uncertain findings to a doctor, clinician review of abnormal outputs, studies without model support, and always "Do not act on this report alone" |

* Findings with status `uncertain` (below 0.80, or not the top class) are marked **"uncertain, refer to doctor"**.
* A "normal" top output is worded as "the model found nothing within its scope", never as "healthy".
* Probabilities are shown with one decimal and never as 100%.
* The note *"DECISION SUPPORT ONLY - NOT A DIAGNOSIS"* is at the top and bottom of every report.

`build_report(...)` returns JSON with `sections`, `studies` (the findings JSONs), `uncertain_finding_ids`,
`disclaimer` and `text` (the plain-text rendering).
