"""User layer on top of the benchmark KB: datasets and algorithms that the user has added and confirmed.

The benchmark KB (assistant/kb/benchmark.csv, dataset_meta.csv) is never modified: it is the one of the paper and of E1.
What the user adds lives in a separate folder (default `kb_user/`, or $AUGPILOT_USER_KB_DIR), outside git and
the public export:
  dataset_meta.csv   one row per confirmed dataset (same columns as assistant/kb/dataset_meta.csv, plus `description`)
  algorithms.json    cards of the algorithms confirmed by the user
  user_runs.jsonl    the user's runs with the same protocol as the benchmark (rows with source=user)
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENV_VAR = "AUGPILOT_USER_KB_DIR"
META_COLS = ["modality", "level", "dataset", "source", "n_rows", "n_cols", "ir", "low_card_frac", "n_min",
             "n_series", "length_T", "dims_D", "has_labels", "n_classes", "n_graphs", "n_nodes", "avg_nodes",
             "avg_edges", "n_features", "description", "confirmed_at"]
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\- ]{0,80}")


def user_kb_dir() -> Path:
    env = os.environ.get(ENV_VAR, "").strip()
    return Path(env) if env else ROOT / "kb_user"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def meta_path() -> Path:
    return user_kb_dir() / "dataset_meta.csv"


def load_meta() -> pd.DataFrame:
    p = meta_path()
    if not p.is_file():
        return pd.DataFrame(columns=META_COLS)
    try:
        return pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=META_COLS)


def add_dataset(row: Dict[str, Any]) -> Dict[str, Any]:
    """Add or update the row of a dataset confirmed by the user. The key is (modality, level, name)."""
    name = str(row.get("dataset", "")).strip()
    if not _NAME.fullmatch(name):
        raise ValueError(f"invalid dataset name: {name!r}")
    r = {c: row.get(c) for c in META_COLS}
    r.update({"dataset": name, "level": row.get("level") or "", "source": "user", "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    df = load_meta()
    if not df.empty:
        same = (df["modality"] == r["modality"]) & (df["dataset"].astype(str) == name) & (df["level"].fillna("").astype(str) == str(r["level"]))
        df = df[~same]
    df = pd.concat([df, pd.DataFrame([r], columns=META_COLS)], ignore_index=True)
    _atomic_write(meta_path(), df.to_csv(index=False))
    return r


def algorithms_path() -> Path:
    return user_kb_dir() / "algorithms.json"


def load_algorithms() -> List[Dict[str, Any]]:
    p = algorithms_path()
    if not p.is_file():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def add_algorithm(card: Dict[str, Any]) -> Dict[str, Any]:
    key = str(card.get("key", "")).strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]{1,60}", key):
        raise ValueError(f"invalid algorithm key: {key!r}")
    cards = [c for c in load_algorithms() if c.get("key") != key]
    card = dict(card, key=key, confirmed_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    cards.append(card)
    _atomic_write(algorithms_path(), json.dumps(cards, indent=1, ensure_ascii=False))
    return card


def mtime_key() -> float:
    """For the load_kb cache: it changes when the user layer changes."""
    t = 0.0
    for p in (meta_path(), algorithms_path(), user_kb_dir() / "user_runs.jsonl"):
        if p.is_file():
            t = max(t, p.stat().st_mtime)
    return t


def runs_path() -> Path:
    return user_kb_dir() / "user_runs.jsonl"


def load_runs() -> List[Dict[str, Any]]:
    p = runs_path()
    out: List[Dict[str, Any]] = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("algorithm") and r.get("dataset"):
                out.append(r)
    return out


def add_runs(rows: List[Dict[str, Any]]) -> int:
    """Adds the user's runs (same format as the rows of bench/results). A row with the same id replaces the previous one."""
    new = {str(r["id"]): dict(r, source="user") for r in rows if r.get("id") and r.get("algorithm") and r.get("dataset")}
    if not new:
        return 0
    old = {str(r.get("id")): r for r in load_runs() if str(r.get("id")) not in new}
    _atomic_write(runs_path(), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [*old.values(), *new.values()]))
    return len(new)
