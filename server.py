import os
import io
import re
import base64
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Body
from fastapi.responses import HTMLResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from xai.xai_engine import (
    load_model,
    preprocess_image,
    predict,
    run_gradcam,
    run_integrated_gradients,
    run_shap,
    device,
    MODEL_PATH,
    DEFAULT_CLASSES,
    ModelUnavailableError
)
from xai.nlp_explainer import generate_clinical_explanation, clean_class_name, is_normal
from xai.report_generator import generate_pdf_report

logger = logging.getLogger("blackboxmd")

# The UI is served by this app, so it needs no CORS. These are the Vite dev server and local addresses.
# TODO(Shraddha): add the Hugging Face Space URL once it exists (or set ALLOWED_ORIGINS there).
DEFAULT_ORIGINS = ("http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000,"
                   "http://localhost:7860,http://127.0.0.1:7860")

def allowed_origins() -> list:
    """Origins from the comma-separated ALLOWED_ORIGINS variable, or the local defaults."""
    value = os.environ.get("ALLOWED_ORIGINS") or DEFAULT_ORIGINS
    return [origin.strip().rstrip("/") for origin in value.split(",") if origin.strip()]

def internal_error(what: str) -> HTTPException:
    """Log the current exception and return a 500 that does not reveal it."""
    logger.exception("%s failed", what)
    return HTTPException(status_code=500, detail="Internal server error")

app = FastAPI(
    title="BLACKBOX MD — XAI Backend API",
    description="Explainable AI research prototype for chest CT classification. Not for clinical use.",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "results"
SAMPLES_DIR = BASE_DIR / "samples"  # 2 demo images per class, committed to the repo
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000  # overlays are rendered at the original size, so this bounds memory use
ALLOWED_FORMATS = ("PNG", "JPEG")  # checked from the file content, not from its extension

os.makedirs(RESULTS_DIR, exist_ok=True)

# "none" is sent by the UI when no XAI method is ticked; "ig" is short for integrated_gradients.
SAMPLE_SUFFIXES = (".png", ".jpg", ".jpeg")
EXPLAIN_METHODS = ("gradcam", "integrated_gradients", "ig", "shap", "all", "none")

def read_image(source):
    """preprocess_image(), but bad image data becomes a 400 instead of a 500."""
    try:
        return preprocess_image(source)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The file is not a readable image")

def check_image(contents: bytes) -> None:
    """413/415 unless this is a PNG or JPEG of at most MAX_PIXELS."""
    try:
        with Image.open(io.BytesIO(contents), formats=ALLOWED_FORMATS) as image:
            pixels = image.width * image.height
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=415, detail="Only valid PNG or JPEG images are accepted")
    if pixels > MAX_PIXELS:
        raise HTTPException(status_code=413, detail=f"The image has more than {MAX_PIXELS // 1_000_000} megapixels")

async def read_upload(file: UploadFile) -> bytes:
    """Contents of an uploaded PNG/JPEG of at most MAX_UPLOAD_BYTES; 413/415 otherwise."""
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    check_image(contents)
    return contents

def read_data_uri(value) -> bytes:
    """Bytes of a base64 PNG/JPEG data URI sent by a client; 4xx otherwise. File paths are never opened."""
    if not isinstance(value, str) or not value.startswith("data:image/"):
        raise HTTPException(status_code=400, detail="Images must be base64 data URIs")
    try:
        contents = base64.b64decode(value.partition(",")[2], validate=True)
    except ValueError:
        raise HTTPException(status_code=400, detail="Images must be base64 data URIs")
    check_image(contents)
    return contents

def report_filename(scan_ref) -> str:
    """ASCII-only PDF file name: HTTP headers cannot carry arbitrary unicode."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(scan_ref))
    return f"BlackBoxMD_Report_{safe}.pdf"

def require_model():
    """load_model(), but missing or unreadable weights become a 503 (degraded mode)."""
    try:
        return load_model()
    except ModelUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))

def get_sample_root() -> Optional[Path]:
    """Return Data/test if the full dataset is present, otherwise the bundled samples/ dir."""
    test_dir = DATA_DIR / "test"
    if test_dir.exists():
        return test_dir
    if SAMPLES_DIR.exists():
        return SAMPLES_DIR
    return None

def find_sample_image_path(sample_class: str, sample_filename: str) -> Optional[Path]:
    """Path of a demo image, or None. Both names come from the client, so nothing outside the class folder is returned."""
    root = get_sample_root()
    if root is None:
        return None
    if sample_class not in {f.name for f in root.iterdir() if f.is_dir()}:
        return None
    if any(part in sample_filename for part in ("/", "\\", "..")):
        return None
    if not sample_filename.lower().endswith(SAMPLE_SUFFIXES):
        return None
    try:
        folder = (root / sample_class).resolve()
        path = (folder / sample_filename).resolve()
        # also stops symlinks and Windows drive or device names
        return path if path.parent == folder and path.is_file() else None
    except (OSError, ValueError):  # e.g. a NUL byte or a name that is too long
        return None

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    if (FRONTEND_DIST / "index.html").exists():
        return FileResponse(FRONTEND_DIST / "index.html")
    return HTMLResponse("<h2>BLACKBOX MD API Server running.</h2>")

@app.get("/api/status")
async def get_status():
    model_exists = os.path.exists(MODEL_PATH)
    try:
        model, classes = load_model()
        model_loaded = True
    except Exception:
        model_loaded = False
        classes = DEFAULT_CLASSES

    clean_classes = [clean_class_name(c) for c in classes]

    return {
        "status": "online" if model_loaded else "degraded",
        "message": "ok" if model_loaded else "Model weights not available: predictions, explanations and reports return 503.",
        "device": str(device),
        "model": "DenseNet-121",
        "model_checkpoint_exists": model_exists,
        "model_loaded": model_loaded,
        "num_classes": len(classes),
        "classes": classes,
        "clean_classes": clean_classes,
        "capabilities": {
            "xai_methods": ["Grad-CAM", "Integrated Gradients", "SHAP"],
            "feature_extraction": True,
            "nlp_explanation": True,
            "pdf_export": True
        }
    }

@app.get("/api/samples")
async def get_samples():
    test_dir = get_sample_root()
    if test_dir is None:
        return {"samples": {}}

    samples = {}
    for class_folder in test_dir.iterdir():
        if class_folder.is_dir():
            class_name = class_folder.name
            files = [
                f.name for f in class_folder.glob("*.png")
            ] + [
                f.name for f in class_folder.glob("*.jpg")
            ] + [
                f.name for f in class_folder.glob("*.jpeg")
            ]
            samples[class_name] = files[:12]  # Return up to 12 sample files per class

    return {"samples": samples}

@app.get("/api/sample-image/{class_name}/{filename}")
async def get_sample_image(class_name: str, filename: str):
    image_path = find_sample_image_path(class_name, filename)
    if not image_path:
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(image_path)

@app.post("/api/predict")
async def handle_predict(
    file: Optional[UploadFile] = File(None),
    sample_class: Optional[str] = Form(None),
    sample_filename: Optional[str] = Form(None)
):
    try:
        if file is not None:
            contents = await read_upload(file)
            original_image, image_tensor = read_image(contents)
            source = f"Uploaded file: {file.filename}"
        elif sample_class and sample_filename:
            image_path = find_sample_image_path(sample_class, sample_filename)
            if not image_path:
                raise HTTPException(status_code=404, detail="Sample image file not found")
            original_image, image_tensor = read_image(image_path)
            source = f"Sample: {sample_class}/{sample_filename}"
        else:
            raise HTTPException(status_code=400, detail="Must provide an uploaded image file or sample_class and sample_filename")

        model, class_names = require_model()
        predicted_index, confidence, probabilities = predict(model, image_tensor, class_names)

        # Convert original image to base64 for preview
        buf = io.BytesIO()
        original_image.resize((256, 256)).save(buf, format="PNG")
        orig_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        raw_class = class_names[predicted_index]
        clean_class = clean_class_name(raw_class)

        # Formatted probability dictionary
        clean_probabilities = {
            clean_class_name(cls): prob for cls, prob in probabilities.items()
        }

        return {
            "source": source,
            "predicted_class": raw_class,
            "clean_class": clean_class,
            "predicted_index": predicted_index,
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 1),
            "probabilities": probabilities,
            "clean_probabilities": clean_probabilities,
            "original_image_base64": f"data:image/png;base64,{orig_b64}"
        }
    except HTTPException:
        raise
    except Exception:
        raise internal_error("Prediction")

@app.post("/api/explain")
async def handle_explain(
    file: Optional[UploadFile] = File(None),
    sample_class: Optional[str] = Form(None),
    sample_filename: Optional[str] = Form(None),
    method: str = Form("all") # "gradcam", "integrated_gradients", "shap", or "all"
):
    """
    Unified Explainability Pipeline:
    Runs visual XAI (Grad-CAM, IG, SHAP), extracts quantitative spatial features
    (Step 5), and generates clinical NLP narrative (Step 6).
    """
    method_list = [m.strip().lower() for m in method.split(",")]
    if any(m not in EXPLAIN_METHODS for m in method_list):
        raise HTTPException(status_code=400, detail=f"Unknown method. Allowed: {', '.join(EXPLAIN_METHODS)}")

    try:
        if file is not None:
            contents = await read_upload(file)
            original_image, image_tensor = read_image(contents)
            source = f"Uploaded file: {file.filename}"
        elif sample_class and sample_filename:
            image_path = find_sample_image_path(sample_class, sample_filename)
            if not image_path:
                raise HTTPException(status_code=404, detail="Sample image file not found")
            original_image, image_tensor = read_image(image_path)
            source = f"Sample: {sample_class}/{sample_filename}"
        else:
            raise HTTPException(status_code=400, detail="Must provide an image file or sample identifiers")

        model, class_names = require_model()
        predicted_index, confidence, probabilities = predict(model, image_tensor, class_names)
        raw_class = class_names[predicted_index]
        clean_class = clean_class_name(raw_class)

        explanations = {}
        primary_features = None

        if "gradcam" in method_list or "all" in method_list:
            gcam_res = run_gradcam(model, image_tensor, predicted_index, original_image)
            explanations["gradcam"] = gcam_res
            if gcam_res and gcam_res.get("features"):
                primary_features = gcam_res["features"]

        if "integrated_gradients" in method_list or "ig" in method_list or "all" in method_list:
            ig_res = run_integrated_gradients(model, image_tensor, predicted_index, original_image)
            explanations["integrated_gradients"] = ig_res
            if not primary_features and ig_res and ig_res.get("features"):
                primary_features = ig_res["features"]

        if "shap" in method_list or "all" in method_list:
            shap_res = run_shap(model, image_tensor, predicted_index, original_image)
            explanations["shap"] = shap_res
            if not primary_features and shap_res and shap_res.get("features"):
                primary_features = shap_res["features"]

        # A Normal prediction gets no description of where the attention lies
        if is_normal(raw_class):
            primary_features = None
            for result in explanations.values():
                if result:
                    result["features"] = None

        # Step 6: Generate the template explanation
        nlp_explanation = generate_clinical_explanation(
            predicted_class=raw_class,
            confidence=confidence,
            features=primary_features,
            probabilities=probabilities,
            map_shown=any(explanations.values())
        )

        # Original image base64
        buf = io.BytesIO()
        original_image.resize((256, 256)).save(buf, format="PNG")
        orig_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

        return {
            "source": source,
            "predicted_class": raw_class,
            "clean_class": clean_class,
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 1),
            "probabilities": probabilities,
            "original_image_base64": orig_b64,
            "explanations": explanations,
            "heatmap_features": primary_features,
            "nlp_explanation": nlp_explanation
        }
    except HTTPException:
        raise
    except Exception:
        raise internal_error("Explanation")

@app.post("/api/report/pdf")
async def handle_generate_pdf_report(
    file: Optional[UploadFile] = File(None),
    sample_class: Optional[str] = Form(None),
    sample_filename: Optional[str] = Form(None),
    scan_id: Optional[str] = Form(None, max_length=100),
    patient_id: Optional[str] = Form(None, max_length=100)
):
    """
    Step 7 Report Generator:
    Generates and downloads a PDF report of the model output.
    """
    try:
        if file is not None:
            contents = await read_upload(file)
            original_image, image_tensor = read_image(contents)
            scan_ref = scan_id or f"CT-UPLOAD-{file.filename[:8]}"
        elif sample_class and sample_filename:
            image_path = find_sample_image_path(sample_class, sample_filename)
            if not image_path:
                raise HTTPException(status_code=404, detail="Sample image file not found")
            original_image, image_tensor = read_image(image_path)
            scan_ref = scan_id or f"CT-{sample_class[:6]}-{sample_filename.split('.')[0]}"
        else:
            raise HTTPException(status_code=400, detail="Must provide an image file or sample identifiers")

        model, class_names = require_model()
        predicted_index, confidence, probabilities = predict(model, image_tensor, class_names)
        raw_class = class_names[predicted_index]

        # Generate Grad-CAM for the report visual
        gcam = run_gradcam(model, image_tensor, predicted_index, original_image)
        gradcam_overlay = gcam["overlay_base64"] if gcam else original_image
        features = gcam.get("features") if gcam else None

        # Generate NLP Narrative
        nlp_data = generate_clinical_explanation(
            predicted_class=raw_class,
            confidence=confidence,
            features=features,
            probabilities=probabilities,
            map_shown=bool(gcam)
        )

        pred_data = {
            "predicted_class": raw_class,
            "confidence": confidence,
            "probabilities": probabilities
        }

        # Build PDF
        pdf_bytes = generate_pdf_report(
            original_image=original_image,
            gradcam_image=gradcam_overlay,
            prediction_data=pred_data,
            features=features,
            nlp_data=nlp_data,
            scan_id=scan_ref,
            patient_id=patient_id or "ANONYMIZED-STUDY"
        )

        filename = report_filename(scan_ref)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            }
        )
    except HTTPException:
        raise
    except Exception:
        raise internal_error("PDF report")

@app.post("/api/report/export-custom-pdf")
async def handle_export_custom_pdf(payload: Dict[str, Any] = Body(...)):
    """
    Direct PDF exporter:
    Accepts pre-computed JSON state (images, prediction, features, nlp)
    and instantly renders a downloadable PDF without recomputing.
    """
    try:
        original_image = payload.get("original_image_base64") or ""
        gradcam_image = payload.get("gradcam_image_base64") or original_image
        if original_image:
            original_image = read_data_uri(original_image)
        if gradcam_image and not isinstance(gradcam_image, bytes):
            gradcam_image = read_data_uri(gradcam_image)
        prediction_data = payload.get("prediction_data", {})
        features = payload.get("features", {})
        nlp_data = payload.get("nlp_data", {})
        scan_id = payload.get("scan_id", "CT-STUDY-CUSTOM")
        patient_id = payload.get("patient_id", "ANONYMIZED-STUDY")

        pdf_bytes = generate_pdf_report(
            original_image=original_image,
            gradcam_image=gradcam_image,
            prediction_data=prediction_data,
            features=features,
            nlp_data=nlp_data,
            scan_id=scan_id,
            patient_id=patient_id
        )

        filename = report_filename(scan_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            }
        )
    except HTTPException:
        raise
    except (AttributeError, KeyError, TypeError, ValueError):
        logger.warning("Custom PDF export: unusable payload", exc_info=True)
        raise HTTPException(status_code=400, detail="The report data is not valid")
    except Exception:
        raise internal_error("Custom PDF export")

@app.get("/api/metrics")
async def get_metrics():
    history_path = BASE_DIR / "models" / "training_history.npy"
    labels_path = RESULTS_DIR / "test_labels.npy"
    preds_path = RESULTS_DIR / "test_predictions.npy"

    history = None
    if history_path.exists():
        try:
            history = np.load(history_path, allow_pickle=True).item()
        except Exception as e:
            logger.warning("Could not load the training history: %s", e)

    test_results = None
    if labels_path.exists() and preds_path.exists():
        try:
            labels = np.load(labels_path)
            preds = np.load(preds_path)
            from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
            acc = float(accuracy_score(labels, preds))
            cm = confusion_matrix(labels, preds).tolist()
            _, class_names = load_model()
            report = classification_report(labels, preds, target_names=class_names, output_dict=True)
            test_results = {
                "accuracy": acc,
                "confusion_matrix": cm,
                "classification_report": report
            }
        except Exception as e:
            logger.warning("Could not load the test results: %s", e)

    return {
        "history": history,
        "test_results": test_results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


