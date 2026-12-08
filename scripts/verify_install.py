#!/usr/bin/env python3
"""Checks the installation: for each of the 210 algorithms it tells whether this machine has its environment (envs/<name>) and its
third-party code (Algorithms/<folder>), and groups the missing ones by cause with the command that fixes them. It downloads and installs nothing.

    python scripts/verify_install.py            # report
    python scripts/verify_install.py --deep     # also imports the key packages of each environment (slower)
    python scripts/verify_install.py --json     # report as JSON

Exit code: 0 if every algorithm can run, 1 otherwise (the six algorithms that need a manual step are expected to be reported
until their code is downloaded: see INSTALL.md).
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assistant import install_check  # noqa: E402

CHECK = {   # same checks as setup_envs.ps1
    "tabular": "import torch, sklearn, imblearn, ctgan, xgboost",
    "argn": "import torch, mostlyai.engine",
    "ts": "import torch, tsgm",
    "ts_tf": "import tensorflow",
    "graph": "import torch, torch_geometric, torch_scatter",
    "gen_extra": "import synthcity.plugins",
}


def env_python(env: str):
    for rel in (f"envs/{env}/Scripts/python.exe", f"envs/{env}/bin/python"):
        if (ROOT / rel).is_file():
            return ROOT / rel
    return None


def deep_check() -> dict:
    out = {}
    for env, code in CHECK.items():
        py = env_python(env)
        if py is None:
            continue
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=300)
        out[env] = "ok" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["import failed"])[-1][:200]
    return out


def main() -> int:
    req = install_check.requirements()
    if not req:
        sys.exit("catalog_info/algorithm_requirements.json not found: run python scripts/gen_requirements.py")
    ok, bad = defaultdict(int), defaultdict(list)
    causes = defaultdict(set)
    for ident in sorted(req):
        mod, key = ident.split(":", 1)
        m = install_check.missing(mod, key)
        if not m:
            ok[mod] += 1
            continue
        bad[mod].append(key)
        for x in m:
            causes[(x["kind"], x["name"], x["how"])].add(ident)
    envs_bad = deep_check() if "--deep" in sys.argv else {}
    total = len(req)
    n_ok = sum(ok.values())
    if "--json" in sys.argv:
        print(json.dumps({"runnable": n_ok, "total": total, "not_runnable": {k: sorted(v) for k, v in bad.items()},
                          "causes": [{"kind": k, "name": n, "how": h, "algorithms": sorted(v)} for (k, n, h), v in sorted(causes.items())],
                          "env_import_checks": envs_bad}, indent=1))
        return 0 if n_ok == total else 1
    print(f"Runnable on this machine: {n_ok} of {total} algorithms "
          f"(tables {ok['tabular']}/122, time series {ok['ts']}/43, graphs {ok['graph']}/45)\n")
    if envs_bad:
        print("Environment import checks:")
        for env, r in envs_bad.items():
            print(f"  {env:10s} {r}")
        print()
    for (kind, name, how), algos in sorted(causes.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        label = f"{kind} {name}"
        shown = ", ".join(sorted(a.split(":", 1)[1] for a in algos)[:6]) + (" ..." if len(algos) > 6 else "")
        print(f"- missing {label}: blocks {len(algos)} algorithm(s) ({shown})\n    fix: {how}")
    if n_ok != total:
        print("\nAlgorithms that are not runnable stay in the catalog and in the rankings (the measured results do not change) "
              "but carry a warning, and the tool refuses to start them.")
    return 0 if n_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
