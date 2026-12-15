"""Modality router: sends a study to the model for its modality and converts the output to the findings JSON.

Findings JSON (one per study):
    {"study_id", "patient_ref", "modality",
     "findings": [{"id", "code", "probability", "status", "evidence": {"heatmap", "location"}}],
     "model_version"}

Findings: the model's top class, plus every other class with probability >= ALTERNATIVE_AT.
status: for the top class with probability >= CONFIDENT_AT, "positive" (an abnormal class) or "negative" (the
normal class); every other finding is "uncertain" (shown as "uncertain, refer to doctor").
evidence.heatmap: URL of the Grad-CAM image for the top class; null for the other findings.
evidence.location: where the Grad-CAM is strongest, as a region of the image (not an anatomical position); null
when there is no heatmap.
"""

import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from reporting.report import NORMAL_CODES

CONFIDENT_AT = 0.80
ALTERNATIVE_AT = 0.20
HOTSPOT_AT = 0.5  # share of the Grad-CAM maximum that counts as "highlighted"
MODALITIES = ("CT", "XRAY", "MRI", "ULTRASOUND")
IN_DEVELOPMENT = {
    "ULTRASOUND": "Ultrasound analysis is in development: the clip was received and stored, but no model analyses it "
                  "yet",
}


class ModelUnavailable(Exception):
    """The model for a modality cannot run (usually: no trained weights yet)."""


@dataclass
class Predictor:
    predict: Callable  # predict(path) -> {"prediction", "probability", optional "probabilities", "gradcam"}
    model_version: str


MODEL_PACKAGES = {"CT": "models.ct", "XRAY": "models.xray", "MRI": "models.mri"}


def _sha256_prefix(path: Path, n=12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _arch_from_metrics(weights: Path):
    """Architecture recorded by train.py in metrics.json next to the weights (X-ray: densenet121 or resnet18)."""
    try:
        return json.loads((weights.parent / "metrics.json").read_text(encoding="utf-8")).get("arch")
    except (OSError, ValueError):
        return None


def load_real_predictor(modality: str) -> Predictor:
    package = MODEL_PACKAGES[modality]
    try:
        common = importlib.import_module(f"{package}.common")
        infer = importlib.import_module(f"{package}.infer")
    except ImportError as e:
        raise ModelUnavailable(f"{modality} model code could not be imported: {e}") from e
    weights = Path(common.default_weights_path() if hasattr(common, "default_weights_path") else common.WEIGHTS_PATH)
    if not weights.is_file():
        raise ModelUnavailable(f"{modality} model weights not found ({weights.name}); the model has not been "
                               "trained or downloaded yet")
    arch = getattr(common, "ARCH", None) or _arch_from_metrics(weights) or weights.stem
    return Predictor(predict=infer.predict, model_version=f"{modality.lower()}/{arch}@sha256:{_sha256_prefix(weights)}")


def probabilities_of(result: dict) -> dict:
    if result.get("probabilities"):
        return dict(result["probabilities"])
    if "pneumonia_probability" in result:  # X-ray model
        p = float(result["pneumonia_probability"])
        return {"NORMAL": 1 - p, "PNEUMONIA": p}
    return {result["prediction"]: float(result["probability"])}


def cam_location(cam) -> Optional[dict]:
    """Describe where a Grad-CAM map is strongest: one of 9 image regions, plus the highlighted share of the image.

    Image left/right, not the patient's side. This is where the model looked, not a measured lesion position.
    """
    if cam is None:
        return None
    cam = np.asarray(cam, dtype=np.float64)
    if cam.ndim != 2 or cam.size == 0 or not np.isfinite(cam).all() or cam.max() <= 0:
        return None
    mask = cam >= HOTSPOT_AT * cam.max()
    ys, xs = np.nonzero(mask)
    w = cam[mask]
    cy = float((ys + 0.5) @ w / w.sum() / cam.shape[0])
    cx = float((xs + 0.5) @ w / w.sum() / cam.shape[1])
    vertical = "upper" if cy < 1 / 3 else "middle" if cy < 2 / 3 else "lower"
    horizontal = "left" if cx < 1 / 3 else "centre" if cx < 2 / 3 else "right"
    region = "centre" if (vertical, horizontal) == ("middle", "centre") else f"{vertical} {horizontal}"
    return {"region": region, "area_percent": round(100 * float(mask.mean()), 1),
            "centre_xy": [round(cx, 3), round(cy, 3)]}


def finding_status(code: str, probability: float, is_top: bool) -> str:
    if not is_top or probability < CONFIDENT_AT:
        return "uncertain"
    return "negative" if code in NORMAL_CODES else "positive"


def to_findings(study: dict, result: dict, model_version: str, heatmap_url: Optional[str]) -> dict:
    probs = probabilities_of(result)
    top = result["prediction"]
    top_p = float(probs.get(top, result["probability"]))
    findings = [{
        "id": f"{study['study_id']}-1",
        "code": top,
        "probability": round(top_p, 4),
        "status": finding_status(top, top_p, True),
        "evidence": {"heatmap": heatmap_url, "location": cam_location(result.get("cam")) if heatmap_url else None},
    }]
    others = sorted(((c, p) for c, p in probs.items() if c != top and p >= ALTERNATIVE_AT), key=lambda cp: -cp[1])
    for n, (code, p) in enumerate(others, start=2):
        findings.append({"id": f"{study['study_id']}-{n}", "code": code, "probability": round(float(p), 4),
                         "status": "uncertain", "evidence": {"heatmap": None, "location": None}})
    return {"study_id": study["study_id"], "patient_ref": study["patient_ref"], "modality": study["modality"],
            "findings": findings, "model_version": model_version}


class ModalityRouter:
    """Picks and caches the predictor for each modality. `overrides` replaces real models (used by tests)."""

    def __init__(self, overrides: Optional[dict] = None):
        self._overrides = overrides or {}
        self._cache = {}

    def predictor(self, modality: str) -> Predictor:
        if modality not in MODALITIES:
            raise ModelUnavailable(f"Unknown modality {modality}")
        if modality in self._overrides:
            return self._overrides[modality]
        if modality in IN_DEVELOPMENT:
            raise ModelUnavailable(IN_DEVELOPMENT[modality])
        if modality not in self._cache:
            self._cache[modality] = load_real_predictor(modality)  # raises ModelUnavailable; not cached then
        return self._cache[modality]

    def analyze_with_details(self, study: dict, input_path: Path, heatmap_path: Path, heatmap_url: str):
        """Returns (findings JSON, {"probabilities": {class: p}}): every class, for the report's probability chart."""
        predictor = self.predictor(study["modality"])
        result = predictor.predict(str(input_path))
        gradcam = result.get("gradcam")
        if gradcam is not None:
            gradcam.save(heatmap_path)
        findings = to_findings(study, result, predictor.model_version, heatmap_url if gradcam is not None else None)
        probs = {c: round(float(p), 4) for c, p in sorted(probabilities_of(result).items(), key=lambda cp: -cp[1])}
        return findings, {"probabilities": probs}

    def analyze(self, study: dict, input_path: Path, heatmap_path: Path, heatmap_url: str) -> dict:
        return self.analyze_with_details(study, input_path, heatmap_path, heatmap_url)[0]
