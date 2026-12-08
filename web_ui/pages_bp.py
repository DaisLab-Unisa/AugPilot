"""Sections of the interface: /copilot, /guided, /control, /catalog, /evidence (Benchmarking), the short-descriptions API
/api/catalog_info/<modality> and the upload of the user's own dataset POST /api/datasets/upload (logic in web_ui/uploads.py).

The pages use the already existing APIs (/api/modalities, /api/modality/<m>/..., /api/assistant/...). There is no computation logic here.
The descriptions are in catalog_info/algorithms_<mod>.json and catalog_info/datasets_<mod>.json (written by hand, outside this module):
missing, unreadable or incomplete files do not produce errors, only empty fields.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from urllib.parse import urlparse

from flask import Blueprint, jsonify, render_template, request

bp = Blueprint("pages", __name__)

CATALOG_INFO_DIR = Path(__file__).resolve().parent.parent / "catalog_info"
MODALITIES = ("tabular", "ts", "graph")


def _read_map(path: Path, warnings: List[str]) -> Dict[str, Any]:
    """Read a JSON {name: card}. Any problem (missing, not JSON, not an object) -> {} and, if the file exists, a warning."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        warnings.append(f"{path.name}: unreadable ({type(e).__name__})")
        return {}
    if not isinstance(data, dict):
        warnings.append(f"{path.name}: expected a JSON object")
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def load_catalog_info(modality: str) -> Dict[str, Any]:
    warnings: List[str] = []
    out: Dict[str, Any] = {
        "algorithms": _read_map(CATALOG_INFO_DIR / f"algorithms_{modality}.json", warnings),
        "datasets": _read_map(CATALOG_INFO_DIR / f"datasets_{modality}.json", warnings),
    }
    if warnings:
        out["warnings"] = warnings
    return out


@bp.route("/copilot")
def copilot():
    from assistant.client import assistant_enabled
    if not assistant_enabled():
        return render_template("assistant_off.html")
    return render_template("copilot.html")


@bp.route("/guided")
def guided():
    return render_template("guided.html")


@bp.route("/control")
def control():
    return render_template("control.html")


@bp.route("/catalog")
def catalog():
    return render_template("catalog.html")


@bp.route("/api/catalog_info/<modality>", methods=["GET"])
def catalog_info(modality: str):
    if modality not in MODALITIES:
        return jsonify({"error": f"unknown modality: {modality}", "valid": list(MODALITIES)}), 404
    return jsonify(load_catalog_info(modality))


@bp.route("/evidence")
def evidence():
    """"Evidence" page: the data come from /api/kb/summary (see web_ui/assistant_bp.py)."""
    return render_template("evidence.html")


@bp.route("/api/datasets/upload", methods=["POST"])
def upload_dataset():
    """Upload a user dataset (multipart: modality, file). Tabular: .csv with the class in the last column;
    ts: .npz with `data` (N,T,D) and, optionally, `labels`. Never overwrites: if the name exists a suffix is added."""
    from assistant import config
    from web_ui import uploads
    origin = request.headers.get("Origin")
    if origin and urlparse(origin).netloc != request.host:     # minimal CSRF defence, as for the machines
        return jsonify({"ok": False, "error": "origin not allowed"}), 403
    mod = (request.form.get("modality") or "").strip()
    if mod == "graph":
        return jsonify({"ok": False, "error": "graphs cannot be uploaded: use the datasets already on disk"}), 400
    if mod not in uploads.EXT:
        return jsonify({"ok": False, "error": "modality must be tabular or ts"}), 400
    limit = config.UPLOAD_MAX_BYTES
    if request.content_length and request.content_length > limit + 64 * 1024:
        return jsonify({"ok": False, "error": f"file too large: maximum {limit // (1024 * 1024)} MB"}), 413
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"ok": False, "error": "no file in the `file` field"}), 400
    raw = f.stream.read(limit + 1)
    try:
        res = uploads.save_upload(mod, f.filename, raw)
    except uploads.UploadError as e:
        return jsonify({"ok": False, "error": str(e)}), e.status
    return jsonify({"ok": True, "dataset": res}), 201
