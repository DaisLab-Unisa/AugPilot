"""A dedicated Python environment for each algorithm supplied by the user (always after the user's confirmation).

    kb_user/envs/<key>   venv made with --system-site-packages from the modality's environment (pandas, numpy, torch are
                         already there), then `pip install --only-binary=:all: -r requirements.txt`: only binary wheels, so
                         no setup.py of a package is executed while installing.
When Docker answers, it also builds the image augpilot-user-<key> (python:3.10-slim + the same wheels); runs then happen in
it without network. The result is written to kb_user/envs/<key>.json and read by the card of the algorithm.

    python -m assistant.kb.user_env --key KEY --algo-dir DIR --base-python PYTHON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

from . import sandbox, user_store

DOCKERFILE = """FROM python:3.10-slim
RUN pip install --no-cache-dir --only-binary=:all: pandas numpy scikit-learn
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt
RUN useradd -m runner
USER runner
"""


def env_dir(key: str) -> Path:
    return user_store.user_kb_dir() / "envs" / key


def env_python(key: str) -> Path:
    d = env_dir(key)
    return d / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def requirements_file(algo_dir: str) -> Path:
    found = sorted(Path(algo_dir).rglob("requirements*.txt"), key=lambda f: len(f.parts))
    return found[0] if found else Path(algo_dir) / "requirements.txt"


def req_hash(algo_dir: str) -> str:
    f = requirements_file(algo_dir)
    return hashlib.sha256(f.read_bytes() if f.is_file() else b"").hexdigest()[:16]


def status(key: str) -> Dict:
    p = env_dir(key).with_suffix(".json")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def ready(key: str, algo_dir: str) -> bool:
    s = status(key)
    return s.get("status") == "ready" and s.get("req_hash") == req_hash(algo_dir) and env_python(key).is_file()


def commands(key: str, algo_dir: str, base_python: str, docker: bool) -> List[List[str]]:
    """The commands prepare() runs, in order (also shown to the user before confirming)."""
    py, req = str(env_python(key)), str(requirements_file(algo_dir))
    cmds = [[base_python, "-m", "venv", "--system-site-packages", str(env_dir(key))]]
    if Path(req).is_file():
        cmds.append([py, "-m", "pip", "install", "--only-binary=:all:", "--disable-pip-version-check", "-r", req])
    if docker:
        cmds.append(["docker", "build", "-t", f"augpilot-user-{key}", "-f", "-", str(Path(req).parent)])
    return cmds


def prepare(key: str, algo_dir: str, base_python: str) -> Dict:
    docker = sandbox.docker_available()
    out = {"status": "failed", "python": str(env_python(key)), "req_hash": req_hash(algo_dir), "image": "", "log": [],
           "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for cmd in commands(key, algo_dir, base_python, docker):
        r = subprocess.run(cmd, input=DOCKERFILE if cmd[0] == "docker" else None, capture_output=True, text=True, timeout=3600)
        out["log"].append({"cmd": " ".join(cmd[:4]) + " ...", "code": r.returncode, "tail": (r.stderr or r.stdout)[-1500:]})
        print(f"{'ok' if r.returncode == 0 else 'FAILED'}: {' '.join(cmd[:5])}", flush=True)
        if cmd[0] == "docker":              # without the image runs fall back to the local process, with the warning
            out["image"] = f"augpilot-user-{key}" if r.returncode == 0 else ""
        elif r.returncode != 0:
            break
    else:
        out["status"] = "ready"
    p = env_dir(key).with_suffix(".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--algo-dir", required=True)
    ap.add_argument("--base-python", default=sys.executable)
    a = ap.parse_args(argv)
    r = prepare(a.key, a.algo_dir, a.base_python)
    print(f"environment {r['status']}: {r['python']}" + (f" (Docker image {r['image']})" if r["image"] else " (no Docker image: runs are not sandboxed)"))
    return 0 if r["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
