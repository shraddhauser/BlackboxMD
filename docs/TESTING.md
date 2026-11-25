# Testing

```bash
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest                        # fast suite: no weights, GPU, internet or dataset needed
python -m pytest -m requires_weights    # needs a checkpoint in models/
```

Expected: `423 passed, 13 deselected` for the fast suite and `13 passed, 423 deselected` with weights. The 13 are
skipped if no checkpoint is found. On Windows one symlink test is skipped unless the account may create symlinks. Most fast tests use an untrained DenseNet-121 and the images in `samples/`.

## Lint and CI

```bash
ruff check .                     # rules in ruff.toml
cd frontend && npm ci && npm run lint && npm run build
```

`.github/workflows/ci.yml` runs the same checks and the fast suite on every push and pull request
(Ubuntu, Python 3.11, Node 20). It uses no weights and no dataset.

## Test files

| File | Tests | What it covers | Why it matters |
|---|---:|---|---|
| `tests/unit/test_preprocess.py` | 15 | Input types, colour modes, 256×256, ImageNet normalisation | A silent preprocessing change would alter every prediction |
| `tests/unit/test_predict.py` | 9 | Valid probabilities, temperature, when T is ignored | A temperature from another checkpoint must not be applied |
| `tests/unit/test_gradcam.py` | 21 | Heatmap range, overlay size equals input size, hot spot position, hooks removed | A shifted overlay would point at the wrong place |
| `tests/unit/test_feature_extractor.py` | 25 | Image-coordinate locations, area not clamped, flat map gives nothing | The report must describe the map it was given |
| `tests/unit/test_nlp_explainer.py` | 111 | Template text: no anatomy, no region for Normal, summary and feature list agree | Prevents invented or contradictory text |
| `tests/unit/test_report.py` | 9 | PDF is built, odd IDs, proportional bars, location note, Normal report | Same rules for the PDF |
| `tests/integration/test_api.py` | 84 (+13 with weights) | Endpoints, response fields, 4xx errors, upload limits, degraded mode | Bad input must give 4xx, not 500, and no weights must give no prediction |
| `tests/integration/test_security.py` | 116 | Path traversal, paths and markup in the PDF export, error messages, CORS | Client input must not reach files on the server |
| `tests/data/test_split_integrity.py` | 8 | No hash in two splits of `split_v2.csv`, all labels present, ratios | Detects leaked identical files |
| `tests/data/test_group_integrity.py` | 25 | No group crosses train/val/test in any fold; each image tested once | Detects near-duplicate leakage |

`tests/report_checks.py` and `tests/conftest.py` hold shared checks and fixtures.

## Coverage

Fast suite, measured on Windows with Python 3.11, without weights:

```bash
python -m pytest --cov=server --cov=xai --cov=ml_common
```

| File | Coverage |
|---|---:|
| `xai/nlp_explainer.py` | 98% |
| `xai/feature_extractor.py` | 96% |
| `xai/report_generator.py` | 100% |
| `server.py` | 86% |
| `ml_common.py` | 46% |
| `xai/xai_engine.py` | 44% |
| `xai/gradcam.py`, `integrated_gradients.py`, `shap_explainer.py`, `xai_common.py` | 0% |
| **Total** | **63%** |

With the weight tests included the total is 65%.

## Not tested

* Integrated Gradients and SHAP: no automated test runs them (most of the untested part of `xai/xai_engine.py`).
* The four files at 0% are unused standalone scripts (see [ARCHITECTURE.md](ARCHITECTURE.md)).
* `train.py`, `evaluate.py` and `scripts/` have no tests and are not in the total above. The data tests check the CSV files the scripts produced.
* The React code has no tests.
* `scripts/smoke_e2e.py` is a script, not a test: it checks that every step answers, not that the answers are right.
