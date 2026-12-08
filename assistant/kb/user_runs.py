"""Runs launched by the user on datasets the user registered: they enter the knowledge base overlay (kb_user/user_runs.jsonl).

Only tabular, only datasets confirmed by the user (never a benchmark dataset). Rows have the format of bench/results; a run
that failed for an environment reason (missing file or package, no GPU) is not recorded, as in the benchmark.
Fidelity and diversity values are taken from the evaluation of the interface when it exists, only for columns the
benchmark also has (fd_<name>), so the percentile scores are computed on the same metrics.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from . import user_store
from .store import canon, load_kb

ENV_ERROR = re.compile(r"No such file|ModuleNotFound|ImportError|CUDA|out of memory|Permission|environment", re.I)


def collect(modality: str = "tabular") -> int:
    """Reads the runtime and evaluation results of the interface and records the ones on user datasets. Returns the rows written."""
    if modality != "tabular":
        return 0
    from .. import evidence
    meta = user_store.load_meta()
    mine = set(meta.loc[meta["modality"] == modality, "dataset"].map(canon)) if not meta.empty else set()
    if not mine:
        return 0
    rt = evidence.tabular_runtime()
    if rt.empty:
        return 0
    rt = rt[rt["ds"].isin(mine)]
    kb = load_kb()
    fd_cols = {c[3:]: c for c in kb.bench.columns if c.startswith("fd_")} if kb is not None else {}
    ev = evidence.tabular_metrics()
    rows: List[Dict[str, Any]] = []
    for _, r in rt.iterrows():
        st = str(r["status"]).upper()
        if st not in ("SUCCESS", "FALLBACK", "FAILED"):
            continue
        if st == "FAILED" and ENV_ERROR.search(str(r.get("error_message") or "")):
            continue
        row = {"id": f"user|tabular|{r['algo']}|{r['ds']}", "modality": modality, "dataset": r["ds"], "algorithm": r["algo"],
               "seed": 0, "epochs": 0, "status": st, "total_time_s": r.get("total_time_s"), "started": str(r.get("timestamp") or "")}
        if st != "FAILED" and not ev.empty:
            m = ev[(ev["ds"] == r["ds"]) & (ev["algo"] == r["algo"])]
            if len(m):
                for c, v in m.iloc[0].items():
                    if c in fd_cols and v == v:
                        row[fd_cols[c]] = float(v)
        rows.append(row)
    return user_store.add_runs(rows)
