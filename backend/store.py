"""File-based storage: one folder per study, one JSON file per report.

Layout under the data directory (default ./var, gitignored; set BACKEND_DATA_DIR to change it):
    studies/<study_id>/meta.json, input.<ext>, findings.json, heatmap.png
    reports/<report_id>.json
IDs are generated here (uuid4 hex) and checked before use, so client input never becomes a path.
"""

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ID_RE = re.compile(r"^[0-9a-f]{32}$")
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "var"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_valid_id(value: str) -> bool:
    return bool(ID_RE.match(value or ""))


class Store:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("BACKEND_DATA_DIR") or DEFAULT_DATA_DIR)
        (self.root / "studies").mkdir(parents=True, exist_ok=True)
        (self.root / "reports").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def _write_json(path: Path, data) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)

    # studies
    def study_dir(self, study_id: str) -> Path:
        if not is_valid_id(study_id):
            raise KeyError(study_id)
        return self.root / "studies" / study_id

    def add_study(self, patient_ref: str, modality: str, content: bytes, suffix: str, extra: dict = None) -> dict:
        study_id = uuid.uuid4().hex
        d = self.study_dir(study_id)
        d.mkdir()
        (d / f"input{suffix}").write_bytes(content)
        meta = {"study_id": study_id, "patient_ref": patient_ref, "modality": modality, "input_file": f"input{suffix}",
                "uploaded_utc": utc_now(), "upload_seq": time.time_ns(), "status": "uploaded", **(extra or {})}
        with self._lock:
            self._write_json(d / "meta.json", meta)
        return meta

    def get_study(self, study_id: str) -> dict:
        try:
            path = self.study_dir(study_id) / "meta.json"
        except KeyError:
            raise KeyError(study_id) from None
        if not path.is_file():
            raise KeyError(study_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def update_study(self, meta: dict) -> None:
        with self._lock:
            self._write_json(self.study_dir(meta["study_id"]) / "meta.json", meta)

    def input_path(self, meta: dict) -> Path:
        return self.study_dir(meta["study_id"]) / meta["input_file"]

    def heatmap_path(self, study_id: str) -> Path:
        return self.study_dir(study_id) / "heatmap.png"

    def studies_for_patient(self, patient_ref: str) -> list:
        studies = []
        for meta_path in (self.root / "studies").glob("*/meta.json"):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["patient_ref"] == patient_ref:
                studies.append(meta)
        return sorted(studies, key=lambda m: (m.get("upload_seq", 0), m["uploaded_utc"], m["study_id"]))

    def save_findings(self, study_id: str, findings: dict) -> None:
        with self._lock:
            self._write_json(self.study_dir(study_id) / "findings.json", findings)

    def get_findings(self, study_id: str):
        path = self.study_dir(study_id) / "findings.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    # reports
    def new_report_id(self) -> str:
        return uuid.uuid4().hex

    def save_report(self, report: dict) -> None:
        if not is_valid_id(report["report_id"]):
            raise ValueError("bad report id")
        with self._lock:
            self._write_json(self.root / "reports" / f"{report['report_id']}.json", report)

    def get_report(self, report_id: str) -> dict:
        if not is_valid_id(report_id):
            raise KeyError(report_id)
        path = self.root / "reports" / f"{report_id}.json"
        if not path.is_file():
            raise KeyError(report_id)
        return json.loads(path.read_text(encoding="utf-8"))
