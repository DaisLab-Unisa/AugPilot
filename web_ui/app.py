#!/usr/bin/env python3
"""
app.py
======
Flask Web Application for Unified Data Augmentation and Metric Evaluation.
Provides REST APIs for:
  - Dataset & Algorithm discovery
  - Constraint file exploration (Denial Constraints for Kamino / SyDC)
  - Asynchronous execution of main.py and evaluate_metrics.py
  - Real-time log streaming and process cancellation
  - Visual analytics, tables, and Plotly interactive chart payloads
  - Time series and graph modalities (run_modality.py): /api/modalities, /api/modality/<mod>/...
  - Optional blueprints: assistant (/assistant) and machines (/machines)
"""

from __future__ import annotations

import os
import re
import sys
import glob
import json
import time
import importlib
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from flask import Flask, render_template, request, jsonify, Response, redirect
from flask_cors import CORS
import pandas as pd

# Path setup to import local modules & access root benchmark scripts
WEB_UI_DIR = Path(__file__).resolve().parent
ROOT_DIR = WEB_UI_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(WEB_UI_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_UI_DIR))

from web_ui.task_manager import TaskManager
from web_ui.analytics_engine import (
    get_available_evaluated_datasets,
    compute_analytics_payload,
)

# Initialize Flask & CORS
app = Flask(
    __name__,
    template_folder=str(WEB_UI_DIR / "templates"),
    static_folder=str(WEB_UI_DIR / "static"),
)
CORS(app)

task_manager = TaskManager()
log = logging.getLogger("web_ui")

# ---------------------------------------------------------------------------
# Blueprints written by other modules: if they are missing (or cannot be imported) the app starts anyway
# and the navigation link is shown as disabled.
# ---------------------------------------------------------------------------
BLUEPRINTS = {
    "assistant": {"module": "web_ui.assistant_bp", "path": "/assistant", "label": "Assistant"},
    "machines": {"module": "web_ui.machines_bp", "path": "/machines", "label": "Machines"},
    "pages": {"module": "web_ui.pages_bp", "path": "/catalog", "label": "Pages"},      # /copilot /guided /control /catalog /api/catalog_info
    "designs": {"module": "web_ui.designs_bp", "path": "/designs", "label": "Layout"},
    "study": {"module": "web_ui.study_bp", "path": "/study", "label": "Study"},     # tool of the study with people (E4-H)   # old /design/N addresses: they redirect to the sections
}
for _name, _info in BLUEPRINTS.items():
    _info["available"] = False
    _info["error"] = None
    try:
        _mod = importlib.import_module(_info["module"])
        app.register_blueprint(_mod.bp)
        _info["available"] = True
    except Exception as _e:   # module not written yet, missing dependency or error: the app starts anyway
        _info["error"] = f"ImportError: {_e}"
        log.warning("blueprint %s not registered: %s", _name, _info["error"])

# Common navigation bar (template _sitenav.html). The "pages" sections are part of the app; "Machines" and "Assistant" depend on the blueprint.
SITE_NAV = [
    ("copilot", "/copilot", "AI assistant", "pages"),
    ("guided", "/guided", "Guided path", "pages"),
    ("catalog", "/catalog", "Catalog", "pages"),
    ("evidence", "/evidence", "Benchmarking", "pages"),
    ("control", "/control", "Control room", "pages"),
]
SITE_NAV_MORE = []      # /machines still answers (it is reached from the Control room); /assistant and /classic redirect


def _nav_items(items):
    out = []
    for key, path, label, bp_name in items:
        info = BLUEPRINTS.get(bp_name) if bp_name else None
        out.append({"key": key, "path": path, "label": label,
                    "available": True if info is None else bool(info.get("available")),
                    "error": None if info is None else info.get("error")})
    return out


@app.context_processor
def _inject_site_nav():
    try:
        from assistant.client import assistant_enabled
        on = assistant_enabled()
    except Exception:  # noqa: BLE001
        on = True
    skip = set() if on else {"copilot", "assistant"}      # ASSISTANT_ENABLED=0: no menu entries for the chats
    return {"site_nav": [i for i in _nav_items(SITE_NAV) if i["key"] not in skip],
            "site_nav_more": [i for i in _nav_items(SITE_NAV_MORE) if i["key"] not in skip], "assistant_enabled": on}


DATASETS_DIR = ROOT_DIR / "datasets"
AUGMENTED_DIR = ROOT_DIR / "augmented_datasets"
RESULTS_DIR = ROOT_DIR / "runtime_results"
EVAL_DIR = ROOT_DIR / "evaluation_metrics"
# Folders dedicated to the runs launched from here (and from the assistant): they do not overwrite the benchmark's
# augmented_datasets/, runtime_results/ or evaluation_metrics/, and their checkpoint is separate.
AUGMENTED_UI_DIR = ROOT_DIR / "augmented_ui"
RESULTS_UI_DIR = ROOT_DIR / "runtime_results_ui"
EVAL_UI_DIR = ROOT_DIR / "evaluation_metrics_ui"


def _tabular_python() -> str:
    """Interpreter of envs/tabular for main.py, evaluate_metrics.py, checkpoint_generator.py (config.ENV_PYTHONS)."""
    try:
        import config as _root_config
        return _root_config.ENV_PYTHONS.get("tabular") or sys.executable
    except Exception:  # noqa: BLE001
        return sys.executable


def _modality_python(mod: str) -> str:
    """Interpreter of envs/<modality> (ts, graph), which has torch for the metrics; sys.executable if the environment does not exist."""
    try:
        import config as _root_config
        return _root_config.get_env_python(mod)
    except Exception:  # noqa: BLE001
        return sys.executable


# Additional modalities (time series, graphs): data and results folders written by run_modality.py
MODALITIES = {
    "tabular": {"name": "Tabular", "data_dir": DATASETS_DIR, "results_dir": RESULTS_DIR},
    # results_dir: CSVs of the benchmark and of the hand-made trials; ui_results_dir: runs launched from the UI and the assistant
    # (run_modality.py --out-dir/--results-dir)
    "ts": {"name": "Time series", "data_dir": ROOT_DIR / "datasets_ts", "results_dir": ROOT_DIR / "runtime_results_ts",
           "ui_results_dir": ROOT_DIR / "runtime_results_ui_ts", "ui_out_dir": ROOT_DIR / "augmented_ui_ts",
           "exts": (".npz",)},
    "graph": {"name": "Graphs", "data_dir": ROOT_DIR / "datasets_graph", "results_dir": ROOT_DIR / "runtime_results_graph",
              "ui_results_dir": ROOT_DIR / "runtime_results_ui_graph", "ui_out_dir": ROOT_DIR / "augmented_ui_graph",
              "exts": (".pt",)},
}
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")


# ---------------------------------------------------------------------------
# Algorithm Metadata Catalog
# ---------------------------------------------------------------------------
# The 20 ids match config.CORE_ALGORITHMS (tabular catalog of the paper). SyDC (Denial Constraints sweep) is not
# an algorithm of the catalog: the classic dashboard launched it from the "SyDC only" evaluation mode, not from here.
# The status (executable/described) is not stored here: it comes from the final KB (assistant/kb/benchmark.csv), see _tabular_algorithms().
ALGORITHM_CATALOG = [
    {
        "id": "smote",
        "name": "SMOTE",
        "category": "Traditional & Fair",
        "desc": "Synthetic Minority Over-sampling Technique via k-NN interpolation.",
    },
    {
        "id": "fair-smote",
        "name": "Fair-SMOTE",
        "category": "Traditional & Fair",
        "desc": "Fairness-aware SMOTE rebalancing sensitive attributes.",
    },
    {
        "id": "smote-cdnn",
        "name": "SMOTE-CDNN",
        "category": "Traditional & Fair",
        "desc": "Combined SMOTE with Deep Neural Network distribution fitting.",
    },
    {
        "id": "prefair",
        "name": "Prefair",
        "category": "Traditional & Fair",
        "desc": "Pre-processing fair data augmentation framework.",
    },
    {
        "id": "goggle",
        "name": "GOGGLE",
        "category": "GAN & VAE",
        "desc": "Generative model (ICLR 2023) that learns the relational structure between variables.",
    },
    {
        "id": "castgan",
        "name": "CasTGAN",
        "category": "GAN & VAE",
        "desc": "Cascaded Generative Adversarial Network for tabular records.",
    },
    {
        "id": "tabfairgan",
        "name": "TabFairGAN",
        "category": "GAN & VAE",
        "desc": "Fair tabular GAN with conditional discriminator penalty.",
    },
    {
        "id": "tvae",
        "name": "TVAE",
        "category": "GAN & VAE",
        "desc": "Tabular Variational Autoencoder with GMM mode normalization.",
    },
    {
        "id": "ctabgan",
        "name": "CTAB-GAN",
        "category": "GAN & VAE",
        "desc": "Conditional Table GAN for mixed continuous and categorical data.",
    },
    {
        "id": "ctabgan-plus",
        "name": "CTAB-GAN+",
        "category": "GAN & VAE",
        "desc": "Enhanced CTAB-GAN with downstream utility and privacy preservation.",
    },
    {
        "id": "ddpm",
        "name": "Tab-DDPM",
        "category": "Diffusion & Advanced",
        "desc": "Denoising Diffusion Probabilistic Model for tabular domains.",
    },
    {
        "id": "tabsyn",
        "name": "TabSyn",
        "category": "Diffusion & Advanced",
        "desc": "Latent tabular diffusion model with VAE embedding.",
    },
    {
        "id": "tabdiff",
        "name": "TabDiff",
        "category": "Diffusion & Advanced",
        "desc": "Fast deterministic score-based tabular diffusion model.",
    },
    {
        "id": "cuts",
        "name": "CUTS",
        "category": "Diffusion & Advanced",
        "desc": "Conditional Universal Tabular Synthesizer.",
    },
    {
        "id": "tabular-argn",
        "name": "Tabular-ARGN",
        "category": "Diffusion & Advanced",
        "desc": "Autoregressive generative network for tabular synthesis.",
    },
    {
        "id": "kamino",
        "name": "Kamino (VLDB 2021)",
        "category": "Constraint-Aware",
        "desc": "Synthesizer with Denial Constraints (DC), Gibbs energy & MCMC repair.",
        "needs_dc": True,
    },
    {
        "id": "syrfd",
        "name": "SyRFDRes",
        "category": "Constraint-Aware",
        "desc": "Relaxed Functional Dependency (RFD) constraint-aware synthesizer.",
        "needs_rfd": True,
    },
]


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    """Entry page: four choices (Copilot, Guided path, Catalog, Control room)."""
    return render_template("home.html")


# The first-run tour is shown once per copy of the tool: the flag lives in a file inside the folder, so a new
# download (a new folder) starts again with the tour and any later opening of the same copy does not show it.
TOUR_FLAG = Path(os.environ.get("AUGPILOT_TOUR_FLAG") or (ROOT_DIR / ".tour_seen"))


@app.route("/api/tour", methods=["GET", "POST"])
def tour_state():
    if request.method == "POST":
        try:
            TOUR_FLAG.write_text("seen\n", encoding="utf-8")
        except OSError:
            pass
    return jsonify({"seen": TOUR_FLAG.exists()})


@app.route("/classic")
def index():
    """The classic dashboard is gone: old links land on the home page."""
    return redirect("/", code=302)


@app.route("/api/status", methods=["GET"])
def get_system_status():
    """Return hardware status, GPU info, active task status."""
    gpu_available = False
    device_name = "CPU"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_available = True
            device_name = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_available = True
            device_name = "Apple Silicon MPS"
    except Exception:
        pass

    active_task = task_manager.get_active_task()

    return jsonify({
        "status": "online",
        "python_executable": sys.executable,
        "gpu_available": gpu_available,
        "device_name": device_name,
        "active_task": active_task.to_dict() if active_task else None,
    })


def _tabular_datasets(include_user: bool = False):
    """List datasets in datasets/ with rows and columns counts. include_user: adds the CSVs uploaded by the user
    (datasets_user/, marked user=True); the classic dashboard does not see them because it launches main.py without --datasets-dir."""
    datasets = []
    dirs = [(DATASETS_DIR, False)]
    if include_user:
        try:
            from assistant import config as _acfg
            ud = _acfg.user_dir("tabular")
            if ud is not None:
                dirs.append((ud, True))
        except Exception:  # noqa: BLE001
            pass
    seen = set()
    for base, is_user in dirs:
        if not base.is_dir():
            continue
        for csv_file in sorted(base.glob("*.csv")):
            if csv_file.stem in seen:
                continue
            seen.add(csv_file.stem)
            item = {"stem": csv_file.stem, "filename": csv_file.name, "rows": 0, "columns": 0, "size_kb": 0}
            if is_user:
                item["user"] = True
            try:
                # Fast row count reading header + line count
                with open(csv_file, "r", encoding="utf-8", errors="ignore") as f:
                    header = f.readline().strip().split(",")
                    n_lines = sum(1 for _ in f)
                item.update({"rows": n_lines, "columns": len(header), "size_kb": round(csv_file.stat().st_size / 1024, 1)})
            except Exception:
                pass
            datasets.append(item)
    return datasets


@app.route("/api/datasets", methods=["GET"])
def list_datasets():
    return jsonify(_tabular_datasets())


@app.route("/api/algorithms", methods=["GET"])
def list_algorithms():
    """Tabular algorithms that can be started from the classic dashboard: only those with at least one completed run in the KB
    (the 'described' ones are shown in the Catalog, they are not offered for execution)."""
    return jsonify([a for a in _tabular_algorithms() if a["runnable"]])


# ---------------------------------------------------------------------------
# Time series and graph modalities
# ---------------------------------------------------------------------------
def _modality_specs(mod: str):
    """Catalog specifications of a modality (ts/graph). Partial or missing catalogs are not an error.

    Returns (list of dicts, error message or None).
    """
    try:
        import modalities
        specs = modalities.list_specs(mod)
    except Exception as e:  # catalog being written by other agents: it is reported, not hidden
        return [], f"{type(e).__name__}: {e}"
    out = []
    for sp in specs:
        d = sp.to_dict()
        d["runnable"] = sp.status != "described" and bool(sp.worker)
        out.append(d)
    return out, None


def _tabular_algorithms():
    """Tabular catalog = config.CORE_ALGORITHMS. Status: executable if the final KB has at least one
    SUCCESS/FALLBACK run for the tabular modality, otherwise described (and not startable). KB missing: wired (startable)."""
    try:
        from config import CORE_ALGORITHMS
    except Exception:
        CORE_ALGORITHMS = [a["id"] for a in ALGORITHM_CATALOG]
    try:
        from assistant.kb import store
        done = store.completed_algos("tabular")
        canon = store.canon_algo
    except Exception:  # noqa: BLE001
        done, canon = None, str
    out = []
    for a in ALGORITHM_CATALOG:
        if a["id"] not in CORE_ALGORITHMS:
            continue
        d = dict(a)
        d["key"] = a["id"]
        d["strategy"] = a.get("category", "")
        d["status"] = "wired" if done is None else "executable" if canon(a["id"]) in done else "described"
        d["runnable"] = d["status"] != "described"
        out.append(d)
    try:  # 86 oversamplers of smote_variants (sv-* keys), status from the KB like the others
        from assistant import catalog as _cat
        for e in list(_cat.sv_entries(done)) + list(_cat.ov_entries(done)) + list(_cat.gx_entries(done)):
            e = dict(e, id=e["key"], category=e["strategy"], desc=e["notes"])
            e["runnable"] = e["status"] != "described"
            out.append(e)
    except Exception:  # noqa: BLE001
        pass
    return out


def _modality_datasets(mod: str):
    cfg = MODALITIES[mod]
    out = []
    seen = set()
    try:
        from assistant import config as _acfg
        user_d = _acfg.user_dir(mod)
    except Exception:  # noqa: BLE001
        user_d = None
    for d, is_user in ((cfg["data_dir"], False), (user_d, True)):
        if d is None or not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in cfg["exts"] and f.stat().st_size > 0 and f.stem not in seen:
                seen.add(f.stem)
                item = {"stem": f.stem, "filename": f.name, "size_kb": round(f.stat().st_size / 1024, 1)}
                if is_user:
                    item["user"] = True
                out.append(item)
    return out


def _check_modality(mod: str):
    if mod not in MODALITIES:
        return jsonify({"error": f"unknown modality: {mod}", "known": list(MODALITIES)}), 404
    return None


@app.route("/api/modalities", methods=["GET"])
def list_modalities():
    """For each modality: algorithm counts by status (executable / wired / described) and dataset counts."""
    result = []
    for mod, cfg in MODALITIES.items():
        if mod == "tabular":
            algos, err = _tabular_algorithms(), None
            n_ds = len({f.stem for f in cfg["data_dir"].glob("*.csv")}) if cfg["data_dir"].is_dir() else 0
            try:
                from assistant import config as _acfg
                ud = _acfg.user_dir("tabular")
                if ud is not None and ud.is_dir():
                    n_ds += len({f.stem for f in ud.glob("*.csv")} - {f.stem for f in cfg["data_dir"].glob("*.csv")})
            except Exception:  # noqa: BLE001
                pass
        else:
            algos, err = _modality_specs(mod)
            n_ds = len(_modality_datasets(mod))
        counts = {"executable": 0, "wired": 0, "described": 0}
        for a in algos:
            counts[a["status"]] = counts.get(a["status"], 0) + 1
        counts["total"] = len(algos)
        result.append({"id": mod, "name": cfg["name"], "counts": counts, "n_datasets": n_ds, "catalog_error": err})
    return jsonify(result)


@app.route("/api/modality/<mod>/algorithms", methods=["GET"])
def modality_algorithms(mod: str):
    bad = _check_modality(mod)
    if bad:
        return bad
    if mod == "tabular":
        return jsonify({"modality": mod, "algorithms": _tabular_algorithms(), "catalog_error": None})
    algos, err = _modality_specs(mod)
    return jsonify({"modality": mod, "algorithms": algos, "catalog_error": err})


@app.route("/api/modality/<mod>/datasets", methods=["GET"])
def modality_datasets(mod: str):
    bad = _check_modality(mod)
    if bad:
        return bad
    if mod == "tabular":
        return jsonify({"modality": mod, "datasets": _tabular_datasets(include_user=True)})
    return jsonify({"modality": mod, "datasets": _modality_datasets(mod)})


def _default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@app.route("/api/run_modality", methods=["POST"])
def run_modality():
    """Launch run_modality.py as an asynchronous task (time series / graphs).

    Payload: {modality, algorithms:[...], datasets:[...], epochs, n_samples?, device?, seed?, confirmed?}
    With more than one algorithm (or more than one combination) confirmed=true is required: the confirmation is asked
    from the user on the client side and checked again here.
    """
    data = request.json or {}
    mod = data.get("modality")
    if mod == "tabular":
        return jsonify({"success": False, "error": "For tabular data use /api/run_augmentation."}), 400
    if mod not in MODALITIES:
        return jsonify({"success": False, "error": f"unknown modality: {mod}"}), 400

    active = task_manager.get_active_task()
    if active:
        return jsonify({"success": False, "error": f"A task ({active.task_id}) is already running."}), 400

    algos = data.get("algorithms") or []
    datasets = data.get("datasets") or []
    if not algos or not datasets:
        return jsonify({"success": False, "error": "Select at least one algorithm and one dataset."}), 400
    if not all(isinstance(x, str) and SAFE_NAME.match(x) for x in list(algos) + list(datasets)):
        return jsonify({"success": False, "error": "Invalid names."}), 400

    specs, err = _modality_specs(mod)
    by_key = {sp["key"]: sp for sp in specs}
    unknown = [a for a in algos if a not in by_key]
    if unknown:
        return jsonify({"success": False, "error": f"Algorithms not in the catalog: {unknown}"}), 400
    not_runnable = [a for a in algos if not by_key[a]["runnable"]]
    if not_runnable:
        return jsonify({"success": False, "error": f"Described-only algorithms (cannot be started): {not_runnable}"}), 400
    known_ds = {d["stem"] for d in _modality_datasets(mod)}
    missing = [d for d in datasets if d not in known_ds]
    if missing:
        return jsonify({"success": False, "error": f"Datasets not found in {MODALITIES[mod]['data_dir'].name}/: {missing}"}), 400

    if len(algos) > 1 and not data.get("confirmed"):
        return jsonify({"success": False, "needs_confirmation": True,
                        "error": f"More than one algorithm ({len(algos)}) x {len(datasets)} datasets: confirmation required."}), 409

    try:
        epochs = int(data.get("epochs", 50))
        seed = int(data.get("seed", 0))
        n_samples = data.get("n_samples")
        n_samples = int(n_samples) if n_samples not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "epochs, seed and n_samples must be integers."}), 400
    if not 1 <= epochs <= 5000:
        return jsonify({"success": False, "error": "epochs must be between 1 and 5000."}), 400
    device = data.get("device", "auto")
    if device == "auto":
        device = _default_device()
    if device not in ("cpu", "cuda"):
        return jsonify({"success": False, "error": "device must be auto, cpu or cuda."}), 400

    cmd = [_modality_python(mod), str(ROOT_DIR / "run_modality.py"), "--modality", mod,
           "--algorithms", *algos, "--datasets", *datasets,
           "--epochs", str(epochs), "--device", device, "--seed", str(seed),
           "--out-dir", str(MODALITIES[mod]["ui_out_dir"]), "--results-dir", str(MODALITIES[mod]["ui_results_dir"])]
    if n_samples:
        cmd += ["--n_samples", str(n_samples)]
    if data.get("no_eval"):
        cmd.append("--no_eval")

    task = task_manager.create_task("modality_run", cmd, ROOT_DIR)
    task_manager.start_task(task)
    return jsonify({"success": True, "task_id": task.task_id, "command": " ".join(cmd)})


def _kb_records(mod: str) -> list:
    """Rows of the benchmark knowledge base (assistant/kb/benchmark.csv) for the modality, with the catalog keys.
    They let the Catalog cards count the measured runs; file = 'benchmark_kb'."""
    try:
        from assistant.kb import store as _kb
        kb = _kb.load_kb()
        if kb is None:
            return []
        df = kb.rows(mod)
        algos = _tabular_algorithms() if mod == "tabular" else _modality_specs(mod)[0]
        keys = {_kb.canon_algo(a.get("key") or a.get("id")): (a.get("key") or a.get("id")) for a in algos}
        out = []
        for r in df.to_dict(orient="records"):
            k = keys.get(_kb.canon_algo(str(r.get("algorithm", ""))))
            if not k:
                continue
            ds = str(r.get("dataset") or "")
            rec = {"file": "benchmark_kb", "algorithm": k, "dataset": ds, "seed": r.get("seed"),
                   "status": r.get("status"), "time_s": r.get("time_s"), "mem_mb": r.get("mem_mb"), "host": r.get("host")}
            if mod == "tabular":
                # same names as the UI's tabular CSVs: dataset with the _min suffix (if the file exists) and total_* columns
                if not ds.endswith("_min") and (DATASETS_DIR / f"{ds}_min.csv").exists():
                    rec["dataset"] = f"{ds}_min"
                rec["total_time_s"], rec["total_mem_peak_mb"] = r.get("time_s"), r.get("mem_mb")
            out.append(rec)
        # NaN (missing measurements) is not valid JSON: null is written, otherwise the page shows "Partial data ... is not valid JSON"
        out = [{k: (None if isinstance(v, float) and v != v else v) for k, v in rec.items()} for rec in out]
        return json.loads(json.dumps(out, default=str)) if out else []
    except Exception as e:  # noqa: BLE001 — KB missing or unreadable: the cards stay on the CSVs
        logging.getLogger(__name__).warning("KB records unavailable for %s: %s", mod, e)
        return []


@app.route("/api/modality/<mod>/results", methods=["GET"])
def modality_results(mod: str):
    """Results CSVs. Query: ?file=<name.csv> (default: the most recent), ?all=1 (all of them, with a 'file' column)."""
    bad = _check_modality(mod)
    if bad:
        return bad
    if mod == "tabular":
        if not request.args.get("all"):
            return get_runtime_results()
        data = get_runtime_results().get_json()
        if isinstance(data, list):  # no CSV: get_runtime_results returns []
            data = {"filename": None, "source": None, "records": []}
        data["records"] = list(data.get("records") or []) + _kb_records(mod)
        return jsonify(data)
    # CSVs of the benchmark/hand-made trials and of the runs launched from the UI (dedicated folders): both are read
    rdirs = [MODALITIES[mod]["results_dir"], MODALITIES[mod]["ui_results_dir"]]
    files = sorted([f for d in rdirs if d.is_dir() for f in d.glob("*.csv")], key=lambda f: f.stat().st_mtime, reverse=True)
    names = [f.name for f in files]
    by_name = {f.name: f for f in files}
    if not files:
        return jsonify({"modality": mod, "files": [], "filename": None,
                        "records": _kb_records(mod) if request.args.get("all") else []})
    try:
        if request.args.get("all"):
            frames = []
            for f in files:
                d = pd.read_csv(f)
                d.insert(0, "file", f.name)
                frames.append(d)
            df = pd.concat(frames, ignore_index=True)
            fname = "all"
            extra = _kb_records(mod)
        else:
            fname = request.args.get("file") or names[0]
            if not SAFE_NAME.match(fname) or fname not in by_name:
                return jsonify({"error": f"file not found: {fname}", "files": names, "records": []}), 404
            df = pd.read_csv(by_name[fname])
        records = json.loads(df.to_json(orient="records")) + (extra if fname == "all" else [])
        return jsonify({"modality": mod, "files": names, "filename": fname, "records": records})
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}", "files": names, "records": []}), 500


@app.route("/api/dc_files", methods=["GET"])
def list_dc_files():
    """Discover available Denial Constraint (.out, .ic, .txt) files."""
    dc_files = []
    paths_to_check = [
        ROOT_DIR / "Algorithms" / "kamino-master" / "testdata",
        DATASETS_DIR,
    ]

    for p in paths_to_check:
        if not p.exists():
            continue
        for ext in ("*.out", "*.ic", "*_dc.txt"):
            for f in p.rglob(ext):
                if f.is_file() and f.stat().st_size > 0:
                    dc_files.append({
                        "filename": f.name,
                        "path": str(f.resolve()),
                        "size_bytes": f.stat().st_size,
                    })

    # Sort and remove duplicates by path
    seen = set()
    unique_files = []
    for item in dc_files:
        if item["path"] not in seen:
            seen.add(item["path"])
            unique_files.append(item)

    return jsonify(sorted(unique_files, key=lambda x: x["filename"]))


# ---------------------------------------------------------------------------
# Checkpoint Discovery, Upload & Generation
# ---------------------------------------------------------------------------
CHECKPOINT_DIR = ROOT_DIR / "checkpoint"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


@app.route("/api/checkpoints", methods=["GET"])
def list_checkpoints():
    """Discover all saved checkpoints in Saved/, checkpoint/, and Algorithms/."""
    from checkpoint_generator import detect_checkpoint_algorithm
    extensions = (".pth", ".pt", ".ckpt", ".pkl", ".joblib", ".bin")
    scan_paths = [
        ROOT_DIR / "checkpoint",
        ROOT_DIR / "Saved" / "checkpoints",
        ROOT_DIR / "Saved" / "trained_models",
        ROOT_DIR / "Saved" / "aux_learners",
        ROOT_DIR / "Algorithms" / "tabsyn-main" / "tabsyn" / "ckpt",
        ROOT_DIR / "Algorithms" / "tabsyn-main" / "tabsyn" / "vae" / "ckpt",
        ROOT_DIR / "Algorithms" / "TabDiff" / "tabdiff" / "ckpt",
        ROOT_DIR / "Algorithms" / "tab-ddpm-main" / "exp_imbalanced",
        ROOT_DIR / "Algorithms" / "tab-ddpm-main_esecuzione_full" / "exp_imbalanced",
        ROOT_DIR / "Algorithms" / "GOGGLE-main" / "models",
    ]

    checkpoints = []
    seen = set()

    for p in scan_paths:
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if f.is_file() and f.suffix in extensions:
                p_str = str(f)
                if "clean_env" in p_str or "site-packages" in p_str or ".ipynb_checkpoints" in p_str:
                    continue
                if p_str in seen:
                    continue
                seen.add(p_str)

                try:
                    rel_p = str(f.relative_to(ROOT_DIR))
                except Exception:
                    rel_p = f.name

                # Infer dataset from path
                dataset_hint = ""
                for part in reversed(f.parent.parts):
                    if part not in ("ckpt", "checkpoints", "models", "wb_0", "tabsyn", "vae", "exp_imbalanced", "Saved"):
                        dataset_hint = part.replace("run_", "")
                        break

                algo = detect_checkpoint_algorithm(f)
                stat = f.stat()
                mtime_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))

                checkpoints.append({
                    "filename": f.name,
                    "rel_path": rel_p,
                    "full_path": str(f.resolve()),
                    "algorithm": algo,
                    "dataset_hint": dataset_hint,
                    "size_kb": round(stat.st_size / 1024, 1),
                    "mtime": mtime_str,
                })

    return jsonify(sorted(checkpoints, key=lambda x: x["rel_path"]))


@app.route("/api/upload_checkpoint", methods=["POST"])
def upload_checkpoint():
    """Upload a custom model checkpoint file to checkpoint/ directory."""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded."}), 400
    
    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "Empty file name."}), 400

    filename = file.filename.replace(" ", "_")
    dest_path = CHECKPOINT_DIR / filename
    file.save(str(dest_path))

    from checkpoint_generator import detect_checkpoint_algorithm
    algo = detect_checkpoint_algorithm(dest_path)
    stat = dest_path.stat()

    return jsonify({
        "success": True,
        "checkpoint": {
            "filename": filename,
            "rel_path": str(dest_path.relative_to(ROOT_DIR)),
            "full_path": str(dest_path.resolve()),
            "algorithm": algo,
            "dataset_hint": "",
            "size_kb": round(stat.st_size / 1024, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
        }
    })


@app.route("/api/generate_from_checkpoint", methods=["POST"])
def generate_from_checkpoint():
    """Launch checkpoint_generator.py as an asynchronous background task."""
    active = task_manager.get_active_task()
    if active:
        return jsonify({"success": False, "error": f"A task ({active.task_id}) is already running."}), 400

    data = request.json or {}
    ckpt_path = data.get("checkpoint_path")
    if not ckpt_path or not Path(ckpt_path).exists():
        return jsonify({"success": False, "error": f"Checkpoint file not found: {ckpt_path}"}), 400

    dataset = data.get("dataset")
    if not dataset:
        return jsonify({"success": False, "error": "Select a reference dataset."}), 400

    dataset_file = DATASETS_DIR / f"{dataset}.csv"
    if not dataset_file.exists():
        matches = list(DATASETS_DIR.glob(f"*{dataset}*.csv"))
        if matches:
            dataset_file = matches[0]
        else:
            return jsonify({"success": False, "error": f"Dataset CSV not found for '{dataset}'"}), 400

    algorithm = data.get("algorithm", "auto")
    n_samples = data.get("n_samples", 1000)
    device = data.get("device", "auto")

    algo_tag = algorithm.lower().replace("-", "_")
    output_filename = data.get("output_filename") or f"{dataset}_from_ckpt.csv"
    out_dir = AUGMENTED_UI_DIR / f"{algo_tag}_checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_filename

    cmd = [
        _tabular_python(),
        str(ROOT_DIR / "checkpoint_generator.py"),
        "--checkpoint", str(ckpt_path),
        "--dataset", str(dataset_file),
        "--algorithm", str(algorithm),
        "--n-samples", str(n_samples),
        "--output-path", str(out_path),
        "--device", str(device),
    ]

    task = task_manager.create_task("checkpoint_generation", cmd, ROOT_DIR)
    task_manager.start_task(task)

    return jsonify({"success": True, "task_id": task.task_id, "command": " ".join(cmd), "output_path": str(out_path)})


@app.route("/api/run_augmentation", methods=["POST"])
def run_augmentation():
    """Launch main.py as an asynchronous background task."""
    active = task_manager.get_active_task()
    if active:
        return jsonify({"success": False, "error": f"A task ({active.task_id}) is already running."}), 400

    data = request.json or {}
    algos = data.get("algorithms", ["all"])
    known = {a["id"] for a in _tabular_algorithms()} | {"all", "oversamplers"}
    unknown = [x for x in algos if x not in known]
    if unknown:
        return jsonify({"success": False, "error": f"Unknown algorithms (not in the catalogue): {unknown}"}), 400
    not_runnable = [a for a in _tabular_algorithms() if not a["runnable"] and a["id"] in algos]
    if not_runnable:
        return jsonify({"success": False, "error": "Described-only algorithms (cannot be started): "
                        f"{[a['id'] for a in not_runnable]}"}), 400
    datasets = data.get("datasets", ["all"])
    n_samples = data.get("n_samples", 1000)
    epochs = data.get("epochs", 1000)
    device = data.get("device", "auto")
    use_gpu = data.get("use_gpu", None)
    resume = bool(data.get("resume", False))   # default: no hidden resume (D-UI); with resume=true the checkpoint of runtime_results_ui/ is used
    dc_file = data.get("dc_file")
    dc_dir = data.get("dc_dir")
    kamino_weights = data.get("kamino_weights", "toggled")

    cmd = [
        _tabular_python(),
        str(ROOT_DIR / "main.py"),
        "--algorithms", *algos,
        "--datasets", *datasets,
        "--epochs", str(epochs),
        "--kamino-weights", str(kamino_weights),
        "--augmented-dir", str(AUGMENTED_UI_DIR),
        "--results-dir", str(RESULTS_UI_DIR),
    ]

    if n_samples is not None and int(n_samples) > 0:
        cmd.extend(["--n-samples", str(n_samples)])

    if use_gpu is True:
        cmd.append("--use-gpu")
    elif use_gpu is False:
        cmd.append("--no-gpu")

    if device != "auto":
        cmd.extend(["--device", str(device)])

    if not resume:
        cmd.append("--no-resume")

    if dc_file:
        cmd.extend(["--dc-file", str(dc_file)])
    elif dc_dir:
        cmd.extend(["--dc-dir", str(dc_dir)])

    task = task_manager.create_task("augmentation", cmd, ROOT_DIR)
    task_manager.start_task(task)

    return jsonify({"success": True, "task_id": task.task_id, "command": " ".join(cmd)})


@app.route("/api/run_evaluation", methods=["POST"])
def run_evaluation():
    """Launch evaluate_metrics.py as an asynchronous background task."""
    active = task_manager.get_active_task()
    if active:
        return jsonify({"success": False, "error": f"A task ({active.task_id}) is already running."}), 400

    data = request.json or {}
    dataset = data.get("dataset", "all")
    algorithms = data.get("algorithms", ["all"])
    bins = data.get("bins", 30)

    cmd = [
        _tabular_python(),
        str(ROOT_DIR / "evaluate_metrics.py"),
        "--dataset", str(dataset),
        "--bins", str(bins),
        "--augmented_dir", str(AUGMENTED_UI_DIR),
        "--output_dir", str(EVAL_UI_DIR),
    ]

    if algorithms and "all" not in algorithms:
        cmd.extend(["--algorithms", *algorithms])

    task = task_manager.create_task("evaluation", cmd, ROOT_DIR)
    task_manager.start_task(task)

    return jsonify({"success": True, "task_id": task.task_id, "command": " ".join(cmd)})


@app.route("/api/stop_task/<task_id>", methods=["POST"])
def stop_task(task_id: str):
    success = task_manager.stop_task(task_id)
    return jsonify({"success": success})


@app.route("/api/logs/<task_id>", methods=["GET"])
def get_task_logs(task_id: str):
    start = int(request.args.get("start", 0))
    res = task_manager.get_logs_from(task_id, start_index=start)
    return jsonify(res)


@app.route("/api/evaluated_datasets", methods=["GET"])
def list_evaluated_datasets():
    datasets = sorted(set(get_available_evaluated_datasets(EVAL_DIR)) | set(get_available_evaluated_datasets(EVAL_UI_DIR)))
    return jsonify(datasets)


def _eval_dir_for(dataset: str) -> Path:
    """Evaluation folder to read for a dataset: the one with the most recent fidelity file
    (UI/assistant evaluations are in evaluation_metrics_ui/). ?source=ui|bench forces the choice."""
    src = (request.args.get("source") or "").lower()
    if src == "ui":
        return EVAL_UI_DIR
    if src == "bench":
        return EVAL_DIR
    best, best_t = EVAL_DIR, -1.0
    for d in (EVAL_DIR, EVAL_UI_DIR):
        for name in (dataset, dataset.replace("_min", "") if "_min" in dataset else f"{dataset}_min"):
            f = d / "fidelity" / f"fidelity_{name}.csv"
            if f.is_file() and f.stat().st_mtime > best_t:
                best, best_t = d, f.stat().st_mtime
    return best


@app.route("/api/analytics/<dataset>", methods=["GET"])
def get_analytics(dataset: str):
    payload = compute_analytics_payload(_eval_dir_for(dataset), dataset)
    return jsonify(payload)


@app.route("/api/runtime_results", methods=["GET"])
def get_runtime_results():
    """Return the most recent augmentation benchmark CSV results."""
    csv_files = sorted(
        [f for d in (RESULTS_DIR, RESULTS_UI_DIR) if d.exists()
         for f in d.glob("augmentation_benchmark_2*.csv") if "summary" not in f.name],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )   # the most recent between the benchmark and the runs launched from the UI/assistant (runtime_results_ui/)
    if not csv_files:
        return jsonify([])

    try:
        df = pd.read_csv(csv_files[0])
        # Cleanly convert NaN to null for strict JSON specification compliance
        records = json.loads(df.to_json(orient="records"))
        return jsonify({
            "filename": csv_files[0].name,
            "source": "ui" if csv_files[0].parent == RESULTS_UI_DIR else "bench",
            "records": records,
        })
    except Exception as e:
        return jsonify({"error": str(e), "records": []})


# ---------------------------------------------------------------------------
# CLI Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):   # Windows: the cp1252 console cannot encode the emoji in the logs
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    port = int(os.environ.get("PORT", 5005))
    print(f"\n=======================================================")
    print(f"🚀 Data Augmentation & Evaluation Web Dashboard")
    host = os.environ.get("HOST", "127.0.0.1")   # to open it to the local network: HOST=0.0.0.0
    print(f"📡 Serving on: http://{host}:{port}")
    for _n, _i in BLUEPRINTS.items():
        print(f"   blueprint {_n}: {'OK' if _i['available'] else 'not available (' + str(_i['error']) + ')'}")
    print(f"📁 Workspace:  {ROOT_DIR}")
    print(f"=======================================================\n")
    app.run(host=host, port=port, debug=False)
