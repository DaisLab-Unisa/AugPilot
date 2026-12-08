#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import shutil
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
ALGORITHMS_DIR = BASE_DIR / "Algorithms"
DATASETS_DIR = BASE_DIR / "datasets"
AUGMENTED_DIR = BASE_DIR / "augmented_datasets"
RESULTS_DIR = BASE_DIR / "runtime_results"

# Flag to include algorithms (kept for backward compatibility)
USE_EXTRA_ALGORITHMS = True

# PreFair: sensitive column per dataset (base dataset name WITHOUT "_min" -> column name).
# Empty on purpose: the datasets have anonymous columns (Attr1, Attr2, ...), so the choice per dataset is up
# to the user. If a dataset is not here, algorithms_runner._prefair_pick_columns falls back to the heuristic on the name
# (sex/gender/race/age) or to the first column with few values. The column used ends up in method_used of the result.
PREFAIR_SENSITIVE = {}

# Default training epochs for deep learning / generative augmentation algorithms
DEFAULT_EPOCHS = 1000

# All algorithms directly available in Algorithms/
CORE_ALGORITHMS = [
    "smote",
    "fair-smote",
    "smote-cdnn",
    "goggle",
    "castgan",
    "tabfairgan",
    "cuts",
    "tabular-argn",
    "prefair",
    "ddpm",
    "ctabgan",
    "ctabgan-plus",
    "tvae",
    "syrfd",
    "tabsyn",
    "tabdiff",
    "kamino",
]

# smote_variants oversamplers (PIANO_OVERSAMPLER.md): keys `sv-<name>` from catalog_info/smote_variants_classes.json
# (scripts/gen_sv_catalog.py). They are not part of CORE_ALGORITHMS: `--algorithms all` is unchanged.
def _load_sv_algorithms():
    import json as _json
    _p = BASE_DIR / "catalog_info" / "smote_variants_classes.json"
    if not _p.exists():
        return []
    return [a["key"] for a in _json.loads(_p.read_text(encoding="utf-8"))["algorithms"]]


SMOTE_VARIANTS_ALGORITHMS = _load_sv_algorithms()


# Extra oversamplers (T1 of PIANO_ESPANSIONE.md): keys `ov-<name>` from catalog_info/os_extra_classes.json, run by
# workers/run_os_extra_worker.py. Like the `sv-*` ones they are not part of CORE_ALGORITHMS.
def _load_ov_algorithms():
    import json as _json
    _p = BASE_DIR / "catalog_info" / "os_extra_classes.json"
    if not _p.exists():
        return []
    return [a["key"] for a in _json.loads(_p.read_text(encoding="utf-8"))["algorithms"]]


OVERSAMPLER_EXTRA_ALGORITHMS = _load_ov_algorithms()


# Extra tabular generative models (T2 of PIANO_ESPANSIONE.md): keys `gx-<name>` from catalog_info/gen_extra_classes.json, run by
# workers/run_gen_extra_worker.py (synthcity in the envs/gen_extra environment). They are not part of CORE_ALGORITHMS.
def _load_gx_algorithms():
    import json as _json
    _p = BASE_DIR / "catalog_info" / "gen_extra_classes.json"
    if not _p.exists():
        return []
    return [a["key"] for a in _json.loads(_p.read_text(encoding="utf-8"))["algorithms"]]


GENERATIVE_EXTRA_ALGORITHMS = _load_gx_algorithms()

# Additional algorithms alias (for backward compatibility)
EXTRA_ALGORITHMS = []

# Algorithms that are only described in the catalogue (surrogate wrappers, no real run in the benchmark):
# `--algorithms all` skips them; they can still be requested by name (main.py prints a warning).
DESCRIBED_ONLY = []  # octree, harmonic and synthetic-llm removed from the tool on 2026-11-25 (user decision)

# Python environment paths for algorithms with isolated environments
def _python_in(env_dir: Path) -> list:
    """Possible python executables inside an environment folder (Linux/macOS and Windows)."""
    if sys.platform == "win32":
        # On Windows a "bin/python" file belongs to a copied Linux/macOS environment: it is not executable.
        return [
            env_dir / "Scripts" / "python.exe",  # venv
            env_dir / "python.exe",              # conda
        ]
    return [env_dir / "bin" / "python"]          # Linux/macOS (venv and conda)


def get_env_python(env_name: str) -> str:
    """Find python executable for a given environment, or fallback to sys.executable.

    Looks first in the project environments (envs/<name>), then in the user's standard
    conda installations. On Windows it looks for Scripts/python.exe and python.exe besides bin/python.
    """
    home = Path.home()
    env_dirs = [BASE_DIR / "envs" / env_name]

    # 1. Detect active conda installation if available in PATH
    conda_exe = shutil.which("conda")
    if conda_exe:
        try:
            conda_base = Path(conda_exe).resolve().parent.parent
            env_dirs.append(conda_base / "envs" / env_name)
        except Exception:
            pass

    # 2. Check standard conda locations relative to current user home
    env_dirs.extend([
        home / "anaconda3" / "envs" / env_name,
        home / "miniconda3" / "envs" / env_name,
        home / "miniforge3" / "envs" / env_name,
        home / "opt" / "anaconda3" / "envs" / env_name,
        Path("/opt/anaconda3/envs") / env_name,
        Path("/opt/miniconda3/envs") / env_name,
        Path("/opt/homebrew/Caskroom/miniconda/base/envs") / env_name,
        ALGORITHMS_DIR / "tab-ddpm-main" / env_name,
        BASE_DIR / "tab-ddpm-main" / env_name,
    ])

    for d in env_dirs:
        for c in _python_in(d):
            if c.exists() and os.access(c, os.X_OK):
                return str(c)
    return sys.executable


def _first_env_python(*names: str) -> str:
    """Python of the first existing environment among `names` (envs/<name>, then conda); otherwise sys.executable."""
    for n in names:
        py = get_env_python(n)
        if py != sys.executable:
            return py
    return sys.executable


# Environments per family. envs/tabular is the common environment (torch cu124, all tabular methods except TabularARGN);
# envs/argn has mostlyai-engine (needs a newer torch). If a dedicated environment exists it takes precedence.
ENV_PYTHONS = {
    "default": sys.executable,
    "tabular": _first_env_python("tabular"),
    "argn": _first_env_python("argn"),
    "clean_env": _first_env_python("clean_env", "tabddpm", "tabular"),
    "goggle_env": _first_env_python("goggle_env2", "goggle_env", "goggle", "tabular"),
    "ts_tf": _first_env_python("ts_tf", "tabular"),  # DEAGO (smote_variants) uses tensorflow
}
