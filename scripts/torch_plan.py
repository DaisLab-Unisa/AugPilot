#!/usr/bin/env python3
"""Chooses the PyTorch build of each environment from the GPU, the NVIDIA driver and the CUDA toolkit of this machine.

Standard library only, so it runs before any environment exists.

    python scripts/torch_plan.py                       # report: what this machine has and the build chosen for each environment
    python scripts/torch_plan.py --json                # the same, as JSON
    python scripts/torch_plan.py --env graph --lock envs_lock/graph.txt --out graph.lock   # lock file with the chosen build
    python scripts/torch_plan.py --check               # compares the torch installed in each envs/<name> with the plan

What decides the build:
  * GPU present or not (nvidia-smi). Without a GPU the CPU build is installed.
  * Compute capability of the GPU: Blackwell (10.x, 12.x) needs a CUDA 12.8 build, so a newer torch than the tested one.
  * CUDA version of the driver (nvidia-smi): a build is used only if the driver supports its CUDA version.
  * The CUDA toolkit (nvcc) is reported, but it is not needed: PyTorch wheels carry their own CUDA runtime.
  * The environment: each one was tested with a torch version (STACKS); that version and its CUDA build are preferred.
    A different torch version is chosen only when the GPU or the driver rule the tested one out, and the plan says so.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = "https://download.pytorch.org/whl/{tag}"
PYG = "https://data.pyg.org/whl/torch-{mm}.0+{tag}.html"

# CUDA builds published for each torch version (PyTorch release matrix) and its companion packages.
BUILDS = {"2.6.0": ["cu124", "cu126", "cu118"], "2.7.1": ["cu126", "cu128", "cu118"], "2.9.1": ["cu126", "cu128", "cu130"]}
COMPANION = {"2.6.0": ("0.21.0", "2.6.0"), "2.7.1": ("0.22.1", "2.7.1"), "2.9.1": ("0.24.1", "2.9.1")}      # torchvision, torchaudio
# Per environment: the torch version it was tested with, and the newer one used when that one cannot run on the GPU.
STACKS = {
    "tabular": {"tested": "2.6.0", "fallback": "2.7.1", "pyg": False},
    "ts": {"tested": "2.6.0", "fallback": "2.7.1", "pyg": False},
    "graph": {"tested": "2.6.0", "fallback": "2.7.1", "pyg": True},
    "argn": {"tested": "2.9.1", "fallback": None, "pyg": False},
}
TORCH_PKGS = ("torch", "torchvision", "torchaudio")


def cuda_num(tag: str) -> tuple[int, int]:
    n = tag[2:]
    return (int(n[:-1]), int(n[-1])) if len(n) == 3 else (int(n[:2]), int(n[2:]))


def min_tag_for(cc: tuple[int, int] | None) -> tuple[int, int]:
    """Lowest CUDA version whose builds contain kernels for this GPU."""
    if cc is None or cc < (10, 0):
        return (11, 8)
    return (12, 8)                                                   # Blackwell


def detect() -> dict:
    """What this machine has. Never raises: a missing tool means 'not present'."""
    info = {"gpu": False, "name": None, "compute_capability": None, "driver": None, "driver_cuda": None, "toolkit": None,
            "platform": sys.platform}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            q = subprocess.run([smi, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
            first = q.stdout.strip().splitlines()[0] if q.returncode == 0 and q.stdout.strip() else ""
            if first:
                name, cc, drv = [x.strip() for x in first.split(",")[:3]]
                info.update(gpu=True, name=name, driver=drv)
                if re.fullmatch(r"\d+\.\d+", cc):
                    info["compute_capability"] = cc
            t = subprocess.run([smi], capture_output=True, text=True, timeout=30).stdout
            m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", t)
            if m:
                info["driver_cuda"] = m.group(1)
                info["gpu"] = True
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    nvcc = shutil.which("nvcc")
    if not nvcc and os.environ.get("CUDA_PATH"):
        cand = Path(os.environ["CUDA_PATH"]) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
        nvcc = str(cand) if cand.is_file() else None
    if nvcc:
        try:
            m = re.search(r"release\s+([\d.]+)", subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30).stdout)
            info["toolkit"] = m.group(1) if m else "unknown"
        except (OSError, subprocess.SubprocessError):
            info["toolkit"] = "unknown"
    return info


def _ver(s: str | None) -> tuple[int, int] | None:
    m = re.match(r"(\d+)\.(\d+)", s or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def wheel_exists(tag: str, torch_ver: str, py_tag: str, timeout: float = 8) -> bool | None:
    """True/False if the PyTorch index lists a wheel of this torch for this platform; None if the index cannot be reached."""
    plat = {"win32": "win_amd64", "linux": "linux_x86_64", "darwin": "macosx"}.get(sys.platform, "")
    try:
        with urllib.request.urlopen(INDEX.format(tag=tag) + "/torch/", timeout=timeout) as r:
            html = r.read().decode("utf8", "ignore")
    except (OSError, ValueError):
        return None
    return bool(re.search(rf"torch-{re.escape(torch_ver)}(%2B|\+){tag}-{py_tag}-{py_tag}-[a-z_0-9]*{plat}", html))


def plan_for(env: str, info: dict, py_tag: str = "cp310", online: bool = True) -> dict:
    st = STACKS[env]
    drv = _ver(info.get("driver_cuda"))
    cc = _ver(info.get("compute_capability"))
    if not info["gpu"]:
        ver, tag, note = st["tested"], "cpu", "no NVIDIA GPU found: CPU build"
        return _make(env, info, ver, tag, True, note)
    need = min_tag_for(cc)
    versions = [(st["tested"], True)] + ([(st["fallback"], False)] if st["fallback"] else [])
    reasons = []
    for ver, tested in versions:
        for tag in BUILDS[ver]:
            n = cuda_num(tag)
            if n < need:
                reasons.append(f"{ver}+{tag}: GPU compute capability {info.get('compute_capability')} needs CUDA >= {need[0]}.{need[1]}")
                continue
            if drv is not None and n > drv:
                reasons.append(f"{ver}+{tag}: driver supports CUDA {info['driver_cuda']} only")
                continue
            if online and wheel_exists(tag, ver, py_tag) is False:
                reasons.append(f"{ver}+{tag}: no wheel for this platform on the PyTorch index")
                continue
            note = "tested combination" if tested else f"torch {st['tested']} cannot run here ({'; '.join(reasons[:2])}): torch {ver} was not tested with this environment"
            return _make(env, info, ver, tag, tested, note)
    return _make(env, info, st["tested"], "cpu", True, "no CUDA build fits this GPU and driver (" + "; ".join(reasons[:3]) + "): CPU build")


def _make(env: str, info: dict, ver: str, tag: str, tested: bool, note: str) -> dict:
    tv, ta = COMPANION[ver]
    suffix = "+" + tag
    mm = "".join(ver.split(".")[:2])
    out = {"env": env, "torch": ver + suffix, "torchvision": tv + suffix, "torchaudio": ta + suffix, "tag": tag, "tested": tested,
           "index_url": INDEX.format(tag=tag), "find_links": PYG.format(mm=".".join(ver.split(".")[:2]), tag=tag) if STACKS[env]["pyg"] else None,
           "pyg_tag": f"pt{mm}{tag}", "gpu": tag != "cpu", "note": note}
    return out


def rewrite_lock(text: str, p: dict) -> str:
    """The lock file with the torch packages (and the PyG wheel tag) replaced by the chosen build."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^(torch|torchvision|torchaudio)==([\d.]+)(\+\S+)?\s*$", line.strip())
        if m:
            out.append(f"{m.group(1)}=={p[m.group(1)].split('+')[0]}+{p['tag']}")
            continue
        m = re.match(r"^(torch[-_]\w+|pyg[-_]lib)==([\d.]+)\+pt\d+\w*\s*$", line.strip())
        if m:
            out.append(f"{m.group(1)}=={m.group(2)}+{p['pyg_tag']}")
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def installed_torch(env: str, envs_dir: Path = ROOT / "envs") -> dict | None:
    py = envs_dir / env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.is_file():
        return None
    try:
        r = subprocess.run([str(py), "-c", "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"],
                           capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        return {"error": "cannot run the environment"}
    if r.returncode != 0:
        return {"error": (r.stderr.strip().splitlines() or ["torch not importable"])[-1][:200]}
    v, c, a = r.stdout.split()
    return {"version": v, "cuda": None if c == "None" else c, "cuda_available": a == "True"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=sorted(STACKS))
    ap.add_argument("--lock")
    ap.add_argument("--out")
    ap.add_argument("--python-tag", default="cp310")
    ap.add_argument("--offline", action="store_true", help="do not ask the PyTorch index whether the wheel exists")
    ap.add_argument("--envs-dir", default=str(ROOT / "envs"), help="folder with the environments, for --check")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    info = detect()
    envs = [a.env] if a.env else sorted(STACKS)
    plans = {e: plan_for(e, info, a.python_tag, not a.offline) for e in envs}
    if a.lock and a.out and a.env:
        Path(a.out).write_text(rewrite_lock(Path(a.lock).read_text(encoding="utf-8"), plans[a.env]), encoding="utf-8")
    bad = 0
    chk = {}
    if a.check:
        for e in envs:
            cur = installed_torch(e, Path(a.envs_dir))
            chk[e] = cur
            if cur is None:
                continue
            ok = "error" not in cur and cur["cuda_available"] == plans[e]["gpu"] and (not plans[e]["gpu"] or (cur["version"].endswith("+" + plans[e]["tag"]) or not plans[e]["tested"]))
            cur["matches_plan"] = ok
            bad += 0 if ok else 1
    if a.json:
        print(json.dumps({"machine": info, "plans": plans, "installed": chk}, indent=1))
    else:
        print(f"GPU: {info['name'] or 'none'}  compute capability: {info['compute_capability'] or '-'}  driver: {info['driver'] or '-'}  "
              f"driver CUDA: {info['driver_cuda'] or '-'}  CUDA toolkit: {info['toolkit'] or 'not installed (not needed)'}")
        for e, p in plans.items():
            line = f"  {e:8s} torch {p['torch']:15s} index {p['index_url']}  [{'tested' if p['tested'] else 'NOT tested'}] {p['note']}"
            print(line)
            if a.check and chk.get(e) is not None:
                print(f"           installed: {chk[e]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
