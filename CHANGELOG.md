# Changelog

## 2.0.0 (not released yet)

### Added

- Grouped 5-fold cross-validation, near-duplicate groups and a split without identical files.
- Temperature from `models/calibration.json` for the matching checkpoint.
- Test suite, CI workflow, ruff configuration and pinned dependencies.
- Dockerfile for a Hugging Face Space.
- Documentation, MIT licence for the code, ODbL notices for dataset-derived files.
- Research-prototype banner in the UI and a disclaimer in every result.

### Changed

- The app prefers the v2 weights, which are downloaded from a GitHub release.
- Overlays have the size of the original image.
- Locations are image coordinates only. `clinical_impression`, `recommended_action` and `key_findings` in the API are now `model_summary`, `next_step` and `feature_list`.
- The UI shows no accuracy figures and runs Grad-CAM only by default.
- Uploads are limited to PNG or JPEG, 5 MB and 16 megapixels.
- CORS is limited to `ALLOWED_ORIGINS`.

### Fixed

- Client input could open files on the server (sample names, and images or text of the custom PDF export).
- Error responses contained internal error text; unknown samples returned 500 instead of 404.
- Without weights the app predicted with an untrained classifier. It now answers 503.
- Probability bars in the PDF were always full.

### Removed

- Dataset and weights from the repository.
- Invented metrics and report text, anatomical location claims, and the old `legacy_ui/`.
- The 96.19% accuracy claim, which could not be reproduced.
