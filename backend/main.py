"""BlackboxMD multimodal API (decision support prototype, not a diagnostic device).

Run from the repository root:  uvicorn backend.main:app --reload
Docs: http://127.0.0.1:8000/docs

POST /studies                    upload one image or clip (+ modality, patient_ref, optional scan_date)
POST /patients/{ref}/analyze     run the matching model on every study of the patient and build a report
GET  /reports/{id}               the combined report (JSON, or plain text with ?format=text)
GET  /studies/{id}/heatmap.png   Grad-CAM image referenced by evidence.heatmap

If frontend/dist exists (cd frontend && npm run build), the web app is served at / as well.
"""

import logging
from datetime import date, timedelta
from pathlib import Path as FilePath
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from reporting import build_report

from .router import ModalityRouter, ModelUnavailable
from .store import Store, utc_now
from .uploads import MAX_UPLOAD_BYTES, UploadError, validate_upload

logger = logging.getLogger("blackboxmd.backend")
PATIENT_REF_PATTERN = r"^[A-Za-z0-9._-]{1,64}$"
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
FRONTEND_DIST = FilePath(__file__).resolve().parent.parent / "frontend" / "dist"


def _check_scan_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise HTTPException(status_code=422, detail="scan_date must be a real date (YYYY-MM-DD)") from None
    if day > date.today() + timedelta(days=1):
        raise HTTPException(status_code=422, detail="scan_date is in the future")
    return day.isoformat()
NOTE = "Decision support only, not a diagnosis. Do not upload real patient identifiers."


def create_app(store: Store = None, router: ModalityRouter = None, frontend_dir: Optional[FilePath] = None) -> FastAPI:
    app = FastAPI(title="BlackboxMD multimodal API", version="0.1.0", description=NOTE)
    app.state.store = store or Store()
    app.state.router = router or ModalityRouter()

    @app.get("/health")
    def health():
        return {"status": "ok", "note": NOTE}

    @app.post("/studies", status_code=201)
    async def upload_study(
        request: Request,
        file: UploadFile = File(...),
        modality: Literal["CT", "XRAY", "MRI", "ULTRASOUND"] = Form(...),
        patient_ref: str = Form(..., pattern=PATIENT_REF_PATTERN,
                                description="Pseudonymous reference (letters, digits, . _ -), not a real identifier"),
        scan_date: Optional[str] = Form(None, pattern=DATE_PATTERN, description="Date the scan was taken (YYYY-MM-DD)"),
    ):
        scan_date = _check_scan_date(scan_date)
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            content, suffix, info = validate_upload(content, modality)
        except UploadError as e:
            raise HTTPException(status_code=e.status, detail=e.detail) from None
        dicom_date = info.pop("dicom_study_date", None)
        extra = {"scan_date": scan_date or dicom_date,
                 "scan_date_source": "entered" if scan_date else "DICOM StudyDate" if dicom_date else None, **info}
        meta = request.app.state.store.add_study(patient_ref, modality, content, suffix, extra)
        return {k: meta.get(k) for k in ("study_id", "patient_ref", "modality", "uploaded_utc", "scan_date", "source",
                                          "status")}

    @app.post("/patients/{patient_ref}/analyze")
    def analyze_patient(request: Request, patient_ref: str = Path(..., pattern=PATIENT_REF_PATTERN)):
        store: Store = request.app.state.store
        router: ModalityRouter = request.app.state.router
        studies = store.studies_for_patient(patient_ref)
        if not studies:
            raise HTTPException(status_code=404, detail="No studies for this patient_ref")
        for meta in studies:
            try:
                findings, details = router.analyze_with_details(
                    meta, store.input_path(meta), store.heatmap_path(meta["study_id"]),
                    f"/studies/{meta['study_id']}/heatmap.png")
                store.save_findings(meta["study_id"], findings)
                meta.update(status="analyzed", reason=None, analyzed_utc=utc_now(), **details)
                meta["findings_json"] = findings
            except ModelUnavailable as e:
                meta.update(status="not_analysed", reason=str(e), probabilities=None)
                meta["findings_json"] = None
            except Exception:
                logger.exception("analysis failed for study %s", meta["study_id"])
                meta.update(status="not_analysed", reason="The model failed on this file", probabilities=None)
                meta["findings_json"] = None
            store.update_study({k: v for k, v in meta.items() if k != "findings_json"})
        report = build_report(store.new_report_id(), patient_ref, utc_now(), studies)
        store.save_report(report)
        return {
            "patient_ref": patient_ref,
            "report_id": report["report_id"],
            "report_url": f"/reports/{report['report_id']}",
            "studies": report["studies"],
            "note": NOTE,
        }

    @app.get("/reports/{report_id}")
    def get_report(request: Request, report_id: str, format: Literal["json", "text"] = Query("json")):
        try:
            report = request.app.state.store.get_report(report_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Report not found") from None
        if format == "text":
            return PlainTextResponse(report["text"])
        return report

    @app.get("/studies/{study_id}/heatmap.png")
    def get_heatmap(request: Request, study_id: str):
        try:
            path = request.app.state.store.heatmap_path(study_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Heatmap not found") from None
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Heatmap not found")
        return FileResponse(path, media_type="image/png")

    dist = frontend_dir if frontend_dir is not None else FRONTEND_DIST
    if (dist / "index.html").is_file():  # mounted last, so the API routes above take precedence
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
