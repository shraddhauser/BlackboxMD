"""Modality router: sends a study to the model for its modality and converts the output to the findings JSON.

Findings JSON (one per study):
    {"study_id", "patient_ref", "modality",
     "findings": [{"id", "code", "probability", "status", "evidence": {"heatmap"}}],
     "model_version"}

Findings: the model's top class, plus every other class with probability >= ALTERNATIVE_AT.
status: "confident" if it is the top class and its probability >= CONFIDENT_AT, otherwise "uncertain".
evidence.heatmap: URL of the Grad-CAM image for the top class; null for the other findings.
"""

import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

CONFIDENT_AT = 0.80
ALTERNATIVE_AT = 0.20
MODALITIES = ("CT", "XRAY", "MRI")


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
    weights = Path(common.WEIGHTS_PATH)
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


def to_findings(study: dict, result: dict, model_version: str, heatmap_url: Optional[str]) -> dict:
    probs = probabilities_of(result)
    top = result["prediction"]
    top_p = float(probs.get(top, result["probability"]))
    findings = [{
        "id": f"{study['study_id']}-1",
        "code": top,
        "probability": round(top_p, 4),
        "status": "confident" if top_p >= CONFIDENT_AT else "uncertain",
        "evidence": {"heatmap": heatmap_url},
    }]
    others = sorted(((c, p) for c, p in probs.items() if c != top and p >= ALTERNATIVE_AT), key=lambda cp: -cp[1])
    for n, (code, p) in enumerate(others, start=2):
        findings.append({"id": f"{study['study_id']}-{n}", "code": code, "probability": round(float(p), 4),
                         "status": "uncertain", "evidence": {"heatmap": None}})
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
        if modality not in self._cache:
            self._cache[modality] = load_real_predictor(modality)  # raises ModelUnavailable; not cached then
        return self._cache[modality]

    def analyze(self, study: dict, input_path: Path, heatmap_path: Path, heatmap_url: str) -> dict:
        predictor = self.predictor(study["modality"])
        result = predictor.predict(str(input_path))
        gradcam = result.get("gradcam")
        if gradcam is not None:
            gradcam.save(heatmap_path)
        return to_findings(study, result, predictor.model_version, heatmap_url if gradcam is not None else None)
