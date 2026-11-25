# Security

BlackboxMD is a student research prototype. It has no authentication and is meant to be run locally. Do not use it
with real patient data.

## Reporting a vulnerability

Please do not open a public issue. Use **Security > Report a vulnerability** on the GitHub page of this repository.

<!-- TODO(Shraddha): turn on "Private vulnerability reporting" in Settings > Security, or give another private contact. -->

Only the current `main` branch is maintained. This is a volunteer project, so there is no guaranteed response time.

## What is protected

* Sample names must match a known class folder and an image inside it; other paths are refused.
* Uploads: PNG or JPEG only (checked from the content), at most 5 MB and 16 megapixels.
* The custom PDF export takes base64 images only, never paths or URLs, and all text is escaped.
* Error responses do not contain internal details; these go to the server log.
* Cross-origin requests are limited to `ALLOWED_ORIGINS` (local addresses by default).

Tests: `tests/integration/test_security.py`, `tests/integration/test_api.py`.

## Known gaps

* No authentication and no rate limit. Integrated Gradients and SHAP use a lot of CPU.
* The size of the JSON body of the custom PDF export is not limited.
* The custom PDF export prints whatever the client sends, so a PDF is not proof of a model output.
