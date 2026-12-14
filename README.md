# BlackboxMD multimodal

Explainable AI research prototype for medical images, organised by imaging modality. **Not a medical device and not
for clinical use.**

| Folder | Status |
|---|---|
| `models/xray/` | Chest X-ray pneumonia classifier: training, evaluation, Grad-CAM and `predict()` written; not trained yet |
| `models/ct/` | Lung CT 4-class classifier from BlackboxMD (trained, v2 weights): `predict()` with Grad-CAM |
| `models/mri/` | ACDC cardiac MRI 5-class classifier (ResNet-18, one slice per patient): training, Grad-CAM and `predict()` written; not trained yet |
| `backend/` | Planned: API serving the models |
| `frontend/` | Planned: web UI |
| `reporting/` | Planned: reports from model outputs |
| `docs/` | Documentation |

No X-ray or MRI results are reported here until a training run has produced their `outputs/metrics.json`.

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
