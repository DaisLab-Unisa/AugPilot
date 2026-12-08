"""Configuration: paths, model, API key (never printed, never returned), limits of the agentic loop."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
KEY_FILE = Path(os.environ.get("CLAUDE_KEY_FILE", str(Path.home() / "Desktop" / "prog" / "ChiaveClaude.json")))  # format {"api_key": "..."}
DEFAULT_MODEL = "claude-sonnet-5-5"

# Folders dedicated to the runs launched from the UI and the assistant (tabular): they do not touch those of the
# benchmark (augmented_datasets/, runtime_results/, evaluation_metrics/) nor their checkpoint.
UI_AUGMENTED_DIR = "augmented_ui"
UI_RESULTS_DIR = "runtime_results_ui"
UI_EVAL_DIR = "evaluation_metrics_ui"
RESULTS_DIRS = ["runtime_results", UI_RESULTS_DIR]   # where the tabular times/statuses are read
# Time series and graphs: run_modality.py writes to augmented_<m>/ and runtime_results_<m>/ (benchmark and manual tests);
# the runs launched from the UI and the assistant use dedicated folders (--out-dir, --results-dir).
UI_OUT_DIRS = {"ts": "augmented_ui_ts", "graph": "augmented_ui_graph"}
UI_RES_DIRS = {"ts": "runtime_results_ui_ts", "graph": "runtime_results_ui_graph"}
BENCH_OUT_DIRS = {"ts": "augmented_ts", "graph": "augmented_graph"}
BENCH_RES_DIRS = {"ts": "runtime_results_ts", "graph": "runtime_results_graph"}
# Datasets uploaded by the user (tabular: CSV with the class in the last column; ts: .npz with `data` (N,T,D) and `labels`).
# There is no upload for graphs. The values can be absolute paths (the tests point them to temporary folders).
USER_DIRS = {"tabular": "datasets_user", "ts": "datasets_user_ts"}
UPLOAD_MAX_BYTES = 50 * 1024 * 1024

# Only paths readable by the tools (relative to ROOT).
READ_DIRS = ["datasets", "datasets_ts", "datasets_graph", "augmented_datasets", "augmented_ts",
             "augmented_graph", "runtime_results", "runtime_results_ts", "runtime_results_graph",
             "evaluation_metrics", UI_AUGMENTED_DIR, UI_RESULTS_DIR, UI_EVAL_DIR,
             "datasets_user", "datasets_user_ts", "augmented_ui_ts", "augmented_ui_graph",
             "runtime_results_ui_ts", "runtime_results_ui_graph"]
DATASET_DIRS = {"tabular": "datasets", "ts": "datasets_ts", "graph": "datasets_graph"}
DATASET_EXT = {"tabular": (".csv",), "ts": (".npz",), "graph": (".pt",)}
MODALITIES = ("tabular", "ts", "graph")


def user_dir(modality: str) -> Optional[Path]:
    """Folder of the datasets uploaded by the user for the modality (None for graphs). It does not create it."""
    d = USER_DIRS.get(modality)
    if d and os.environ.get("AUGPILOT_USER_BASE"):      # studies: each session has its own uploads folder, empty at the start
        return Path(os.environ["AUGPILOT_USER_BASE"]) / d
    return (ROOT / d) if d else None

LIMITS = {"max_steps": 10, "max_seconds": 300.0, "max_total_tokens": 80_000, "max_output_tokens": 2048,
          "max_tool_result_chars": 12_000}
CONFIRM_MAX_ALGOS = 1     # beyond this number of algorithms the user's confirmation is needed
CONFIRM_MAX_DATASETS = 1
CONFIRM_MAX_EPOCHS = 5    # beyond these epochs the user's confirmation is needed

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


def get_model() -> str:
    return os.environ.get("ASSISTANT_MODEL", "").strip() or DEFAULT_MODEL


def get_api_key() -> Tuple[Optional[str], str]:
    """Return (key, origin). Order: ANTHROPIC_API_KEY, then ChiaveClaude.json.
    Origin: 'env' | 'file' | 'missing' | 'invalid file'. It does not look for other keys."""
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if k:
        return k, "env"
    try:
        if KEY_FILE.is_file():
            k = str(json.loads(KEY_FILE.read_text(encoding="utf-8")).get("api_key", "")).strip()
            return (k, "file") if k else (None, "invalid file")
    except (OSError, ValueError, AttributeError):
        return None, "invalid file"
    return None, "missing"


def safe_path(rel: str) -> Path:
    """Resolve a path relative to ROOT, allowing only files under READ_DIRS."""
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise ValueError("invalid path")
    p = Path(rel)
    if p.is_absolute() or p.drive:
        raise ValueError("absolute paths are not allowed")
    full = (ROOT / p).resolve()
    for d in READ_DIRS:
        base = (ROOT / d).resolve()
        if base in full.parents:
            if not full.is_file():
                raise FileNotFoundError(f"file does not exist: {rel}")
            return full
    raise PermissionError(f"path outside the allowed folders: {READ_DIRS}")
