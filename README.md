# BlackboxMD multimodal

Explainable AI research prototype for medical images, organised by imaging modality. **Not a medical device and not
for clinical use.**

| Folder | Status |
|---|---|
| `models/xray/` | Chest X-ray pneumonia classifier (DenseNet-121, trained once on Colab): test accuracy 89.4%, AUROC 0.972, specificity only 72.6%, see its README |
| `models/ct/` | Lung CT 4-class classifier: BlackboxMD v2, and v3 retrained with style standardisation (used when present): `predict()` with Grad-CAM |
| `models/mri/` | ACDC cardiac MRI 5-class classifier (ResNet-18, one slice per patient, trained once on Colab): test accuracy 56% (95% CI 42-70%) on 50 patients; weak, see its README |
| `backend/` | FastAPI: upload studies (image, DICOM, NIfTI, ultrasound clip), modality router, findings JSON, combined report |
| `frontend/` | React web app: upload, Grad-CAM, results, PDF report form |
| `reporting/` | Fixed 6-section report per patient (information, findings, cross-scan comparison, impression, recommendation, explainability) |
| ultrasound | Upload and checks only; the model is in development |
| `docs/` | Documentation |

X-ray numbers come from `models/xray/outputs/metrics.json`. Uploading one scan or two gives identical results (no
fusion model): [docs/results/single_vs_two_scans.md](docs/results/single_vs_two_scans.md). MRI numbers come from `models/mri/outputs/metrics.json`.

## Run (Windows, one command)

```bat
run.bat
```

It creates `.venv` and installs the requirements (first run only), downloads all model weights (each checked by SHA-256),
builds the web app (first run, or `run.bat rebuild` after frontend changes; needs Node.js), then serves the app and
the API at http://127.0.0.1:8000 and opens it. Stop it with Ctrl+C.

Weights are not in git. `run.bat` downloads the X-ray, MRI and CT v3 weights from the release
[`multimodal-weights-v1`](https://github.com/shraddhauser/BlackboxMD/releases/tag/multimodal-weights-v1)
(`python scripts/download_weights.py`) and the CT v2 weights from BlackboxMD's `v2.0-weights` release. A study whose
weights are missing shows as "not analysed". Run it locally only: there is no login,
and real patient data must not be uploaded.

## Manual setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
uvicorn backend.main:app --port 8000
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
