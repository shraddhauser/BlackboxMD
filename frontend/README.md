# Frontend (React + Vite + Tailwind)

The web app for the backend: upload up to two scans of one patient (PNG, JPG, DICOM; NIfTI for MRI) and an optional
lung ultrasound clip, run the models, see Grad-CAM and the report, and download the report as a PDF form.

## Run

Easiest, from the repository root: `run.bat` (builds this app once and serves it with the API at
http://127.0.0.1:8000). After changing `src/`, run `run.bat rebuild`.

For development with hot reload, in two terminals:

```bash
# repository root
.venv\Scripts\python -m uvicorn backend.main:app --port 8000
# frontend/
npm ci
npm run dev        # http://localhost:5173, /api is proxied to the backend
```

Set `VITE_API_URL` only if the backend runs somewhere else.

## Where things are

| File | Purpose |
|---|---|
| `src/lib/api.js` | Backend calls: `POST /studies`, `POST /patients/{id}/analyze`, `GET /reports/{id}`, heatmaps |
| `src/pages/Dashboard.jsx` | Upload cards (modality and scan date per scan), ultrasound card, results |
| `src/components/Ultrasound.jsx` | Ultrasound clip checks (MP4/WebM, 3-60 s, at least 480 x 360, under 100 MB); "in development" |
| `src/lib/report.js` | PDF report laid out as an EHR-style form in the site colours |
| `src/components/Progress.jsx` | "Analysis in progress" panel with the run's steps while uploads and models run |
| `src/components/Viewer.jsx` | Image, DICOM (Cornerstone) and NIfTI placeholder viewer |

Patient identifiers must be pseudonyms (`^[A-Za-z0-9._-]{1,64}$`); left empty, a random one is created.
