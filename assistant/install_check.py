"""Installation check: does an algorithm have its environment (envs/<name>) and its third-party code (Algorithms/<folder>) on this machine?

The requirements per algorithm are in catalog_info/algorithm_requirements.json (scripts/gen_requirements.py). The recommender uses
them to warn, `_validate_run` to refuse a run that cannot start, and scripts/verify_install.py for the full report.
Algorithms without third-party code (the project's own implementations) have an empty `folders` list: only the environment counts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
_REQ: Dict[str, Any] = {}

# Folders that `scripts/fetch_algorithms.py` cannot rebuild by itself, and how to obtain them (same text as INSTALL.md).
MANUAL = {
    "SyRFDRes": "SyRFDRes has no public repository: ask its authors and place the folder at Algorithms/SyRFDRes.",
    "SMOTE-CDNN-main": "clone https://github.com/coksvictoria/SMOTE-CDNN into Algorithms/SMOTE-CDNN-main (our compatibility patch is not published).",
    "tab-ddpm-main": "clone https://github.com/yandex-research/tab-ddpm into Algorithms/tab-ddpm-main (our compatibility patch is not published).",
}


def requirements() -> Dict[str, Any]:
    if not _REQ:
        p = ROOT / "catalog_info" / "algorithm_requirements.json"
        _REQ.update(json.loads(p.read_text(encoding="utf-8"))["requirements"] if p.is_file() else {})
    return _REQ


def missing(modality: str, key: str) -> List[Dict[str, str]]:
    """What is missing to run the algorithm here: [{'kind': 'env'|'code', 'name': ..., 'how': ...}]. Empty = it can run."""
    r = requirements().get(f"{modality}:{str(key).lower().strip()}")
    if not r:
        return []
    out: List[Dict[str, str]] = []
    env = r.get("env")
    if env and env != "main" and not (ROOT / "envs" / env).is_dir():
        how = ("pip install synthcity==0.2.12 opacus==1.4.1 in envs/gen_extra (Python 3.10)" if env == "gen_extra"
               else f"run scripts/setup_envs.ps1 -Envs {env}")
        out.append({"kind": "env", "name": env, "how": how})
    for f in r.get("folders") or []:
        if not (ROOT / "Algorithms" / f).is_dir():
            out.append({"kind": "code", "name": f, "how": MANUAL.get(f, "run scripts/fetch_algorithms.py")})
    return out


def explain(modality: str, key: str) -> str:
    """One sentence for the user and the agent, or an empty string if the algorithm can run."""
    m = missing(modality, key)
    if not m:
        return ""
    return "cannot run on this machine: " + "; ".join(f"{x['kind']} '{x['name']}' missing ({x['how']})" for x in m)
