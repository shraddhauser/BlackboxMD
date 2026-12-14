# BlackboxMD multimodal

Explainable AI research prototype for medical images, organised by imaging modality. **Not a medical device and not
for clinical use.**

| Folder | Status |
|---|---|
| `models/xray/` | Chest X-ray pneumonia classifier (DenseNet-121, trained once on Colab): test accuracy 89.4%, AUROC 0.972, specificity only 72.6%, see its README |
| `models/ct/` | Lung CT 4-class classifier from BlackboxMD (trained, v2 weights): `predict()` with Grad-CAM |
| `models/mri/` | ACDC cardiac MRI 5-class classifier (ResNet-18, one slice per patient): training, Grad-CAM and `predict()` written; not trained yet |
| `backend/` | FastAPI: upload studies, modality router, findings JSON, combined report |
| `frontend/` | Planned: web UI |
| `reporting/` | Fixed-template report per patient (Findings, Cross-scan comparison, Impression, Recommendation) |
| `docs/` | Documentation |

X-ray numbers come from `models/xray/outputs/metrics.json`. No MRI results are reported until a training run has
produced `models/mri/outputs/metrics.json`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Secrets: copy `.env.example` to `.env` if you need it. `.env`, `kaggle.json`, datasets and weight files are
gitignored and must never be committed.

## Chest X-ray model

See [models/xray/README.md](models/xray/README.md).

## Lung CT model

See [models/ct/README.md](models/ct/README.md).

## Cardiac MRI model

See [models/mri/README.md](models/mri/README.md).

## API and reports

`uvicorn backend.main:app` from the repository root. See [backend/README.md](backend/README.md) and
[reporting/README.md](reporting/README.md). Decision support only, not a diagnosis.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```
