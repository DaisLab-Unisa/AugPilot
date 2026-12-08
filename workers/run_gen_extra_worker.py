#!/usr/bin/env python3
"""Extra tabular generators (T2 of PIANO_ESPANSIONE.md): `gx-*` keys, list in catalog_info/gen_extra_classes.json.

One process per run: reads the CSV (last column = target), trains the generator on the WHOLE TABLE (features + target,
like the other generators of the project, for example TVAE and CTAB-GAN) and writes `n` synthetic rows with the same columns
(n = --n_samples, by default the number of rows of the CSV). Last stdout line: JSON with status, method_used, timings, memory.
In the benchmark (`bench/run_tab_job.py`) the generators receive only the minority class of the train set (constant target) and n = rows to generate;
only `gx-tabfairgdt` receives the two-class table (the fair tree decides the class) and the job then keeps the minority class.
Checks (run FAILED if they fail): same columns, finite values, no empty output, at least one row that is not a copy
of a real row (multiset, 6 decimals), at least one row per class present in the input if the input has 2+ classes.
No parameter search: the configuration used is declared in `method_used`.

Packages: arfpy, tabfairgdt and ForestDiffusion live in the `tabular` environment or in `envs/gen_extra_pkgs`
(`pip install --target envs/gen_extra_pkgs --no-deps arfpy tabfairgdt ForestDiffusion`, or the folder given by
GEN_EXTRA_PKGS), appended at the END of sys.path. The four synthcity methods (nflow, adsgan, bayesian_network, privbayes) run
in the `envs/gen_extra` environment (Python 3.10, synthcity 0.2.12, torch 2.2.2, opacus==1.4.1): `algorithms_runner.run_gen_extra`
chooses the interpreter based on the key.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

_WORKER_DIR = Path(__file__).resolve().parent
_BASE_DIR = _WORKER_DIR.parent
for _p in (str(_BASE_DIR), str(_WORKER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from seed_util import apply_env_seed  # noqa: E402

for _extra in (os.environ.get("GEN_EXTRA_PKGS"), str(_BASE_DIR / "envs" / "gen_extra_pkgs"),
               str(_BASE_DIR / "envs" / "gen_extra_light" / "site")):
    if _extra and Path(_extra).is_dir() and _extra not in sys.path:
        sys.path.append(_extra)  # at the end: what is in the environment wins

SYNTHCITY_PARAMS = {"nflow": {"n_iter": 500}, "adsgan": {"n_iter": 1000}, "bayesian_network": {}, "privbayes": {}}


# ----------------------------------------------------------------------------- utilities
def _keys(arr: np.ndarray) -> list[tuple]:
    return [tuple(r) for r in np.round(np.asarray(arr, dtype=float), 6).tolist()]


def _col_kinds(df: pd.DataFrame) -> dict:
    """'cat' = integers with <= 10 distinct values, 'int' = integers with more values, 'float' otherwise."""
    kinds = {}
    for c in df.columns:
        v = df[c].to_numpy(dtype=float)
        is_int = bool(np.all(np.isfinite(v)) and np.all(np.equal(np.mod(v, 1), 0)))
        kinds[c] = "cat" if (is_int and df[c].nunique() <= 10) else ("int" if is_int else "float")
    return kinds


def _snap_labels(values: pd.Series, labels: np.ndarray) -> np.ndarray:
    """Maps the generated target to the nearest original label."""
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    lab = np.asarray(sorted(labels), dtype=float)
    return lab[np.abs(v[:, None] - lab[None, :]).argmin(axis=1)]


def _drop_constant(df: pd.DataFrame):
    const = {c: df[c].iloc[0] for c in df.columns if df[c].nunique() == 1}
    return df.drop(columns=list(const)), const


def _restore_constant(out: pd.DataFrame, const: dict, columns: list) -> pd.DataFrame:
    for c, v in const.items():
        out[c] = v
    return out[columns]


def _pick_protected(feats: pd.DataFrame):
    """Protected attribute: config.PREFAIR_SENSITIVE if present, then a binary column whose name contains
    sex/gender/race/age, then the first binary column, then a proxy (first feature split at the median)."""
    try:
        import config as _cfg
        sens = [c for c in (getattr(_cfg, "PREFAIR_SENSITIVE", {}) or {}).get("columns", []) if c in feats.columns]
        if sens and feats[sens[0]].nunique() == 2:
            return sens[0], "config.PREFAIR_SENSITIVE"
    except Exception:  # noqa: BLE001
        pass
    for c in feats.columns:
        if any(t in c.lower() for t in ("sex", "gender", "race", "age")) and feats[c].nunique() == 2:
            return c, "binary column with a sensitive name"
    for c in feats.columns:
        if feats[c].nunique() == 2:
            return c, "first binary column"
    return feats.columns[0], "proxy: first feature split at the median"


# ----------------------------------------------------------------------------- methods (return DataFrame, description)
def run_arf(df, target, n, seed):
    from arfpy import arf
    cols = list(df.columns)
    x = df.copy()
    kinds = _col_kinds(x)
    for c in cols:
        if kinds[c] == "cat" or c == target:
            x[c] = x[c].astype(int).astype("category") if kinds[c] == "cat" else x[c].astype("category")
    x, const = _drop_constant(x)
    np.random.seed(seed)
    m = arf.arf(x=x, num_trees=30, delta=0, max_iters=10, early_stop=True, verbose=False, min_node_size=5, random_state=seed)
    m.forde()
    syn = m.forge(n=n)
    for c in syn.columns:
        syn[c] = pd.to_numeric(syn[c].astype(str), errors="coerce")
    return _restore_constant(syn, const, cols), "ARF (arfpy): 30 trees, min_node_size 5, whole table"


def run_forestdiffusion(df, target, n, seed):
    from ForestDiffusion import ForestDiffusionModel
    feats = [c for c in df.columns if c != target]
    fx = df[feats]
    kinds = _col_kinds(fx)
    bin_idx = [i for i, c in enumerate(feats) if kinds[c] == "cat" and fx[c].nunique() == 2]
    cat_idx = [i for i, c in enumerate(feats) if kinds[c] == "cat" and fx[c].nunique() > 2]
    int_idx = [i for i, c in enumerate(feats) if kinds[c] == "int"]
    y = df[target].to_numpy()
    two = len(np.unique(y)) >= 2
    params = dict(n_t=50, duplicate_K=100, diffusion_type="flow", model="xgboost", max_depth=7, n_estimators=100, eta=0.3,
                  n_jobs=min(8, os.cpu_count() or 1), seed=seed, bin_indexes=bin_idx, cat_indexes=cat_idx, int_indexes=int_idx)
    m = ForestDiffusionModel(fx.to_numpy(dtype=float), label_y=y if two else None, **params)
    arr = np.asarray(m.generate(batch_size=n))
    if arr.shape[1] == len(feats) + 1:
        out = pd.DataFrame(arr, columns=feats + [target])
    elif not two:
        out = pd.DataFrame(arr, columns=feats)
        out[target] = y[0]
    else:
        raise RuntimeError(f"ForestDiffusion returns {arr.shape[1]} columns, expected {len(feats) + 1}")
    out[target] = _snap_labels(out[target], np.unique(y))
    return out[list(df.columns)], ("ForestDiffusion (Forest-Flow, xgboost, n_t 50, duplicate_K 100), "
                                   + ("class-conditional with label_y" if two else "single class: without label_y"))


def run_tabfairgdt(df, target, n, seed):
    from tabfairgdt import TABFAIRGDT
    feats = df.drop(columns=[target])
    prot, origin = _pick_protected(feats)
    x = df.copy()
    if origin.startswith("proxy"):
        src, prot = prot, "prot_proxy"
        x[prot] = (feats[src] > feats[src].median()).astype(int)
    kinds = _col_kinds(x)
    dtype_map = {c: ("category" if (c in (target, prot) or kinds[c] == "cat") else ("int" if kinds[c] == "int" else "float"))
                 for c in x.columns}
    for c, t in dtype_map.items():
        if t == "category":
            x[c] = x[c].astype("category")
    g = TABFAIRGDT(protected_attribute=prot, target=target, dtype_map=dtype_map, criterion="dp", seed=seed, parallel=False,
                   verbose=False)
    g.fit(x, lamda=0.5)
    # the class comes out of the fair tree: the number of minority rows cannot be requested. With 2+ classes,
    # 3 x n / minority share rows are requested (between 200 and 50000) and the job then keeps the minority class; with a single class, n.
    vc = df[target].value_counts()
    p_min = float(vc.min() / vc.sum()) if len(vc) >= 2 else 1.0
    k = n if len(vc) < 2 else int(min(50000, max(200, math.ceil(n / max(p_min, 0.05) * 3))))
    syn = g.generate(k=k).copy()
    if prot == "prot_proxy":
        syn = syn.drop(columns=[prot])
    for c in syn.columns:
        if str(syn[c].dtype) == "category":
            syn[c] = pd.to_numeric(syn[c].astype(str), errors="coerce")
    return syn[list(df.columns)], (f"TabFairGDT (criterion dp, lamda 0.5); protected attribute: {prot} ({origin}); "
                                   "no dataset has a real protected attribute")


def run_synthcity(plugin):
    def _run(df, target, n, seed):
        import torch
        from synthcity.plugins import Plugins
        from synthcity.plugins.core.dataloader import GenericDataLoader
        torch.manual_seed(seed)
        np.random.seed(seed)
        cols = list(df.columns)
        fit_df = df.reset_index(drop=True)
        const = {}
        if plugin == "bayesian_network" or df[target].nunique() == 1:
            # the plugin loses constant columns (KeyError in the decoder); with a single class the target is constant
            fit_df, const = _drop_constant(fit_df)
        params = dict(SYNTHCITY_PARAMS[plugin])
        gen = Plugins().get(plugin, **params)
        kw = {"target_column": target} if target in fit_df.columns else {}
        gen.fit(GenericDataLoader(fit_df, **kw))
        out = gen.generate(count=n).dataframe()
        out = out.reset_index(drop=True)
        if target in out.columns:
            out[target] = _snap_labels(out[target], np.unique(df[target]))
        out = _restore_constant(out, const, cols) if const else out[cols]
        note = f"synthcity {plugin} {params or 'default parameters'}"
        if const:
            note += f"; constant columns removed before the fit and restored afterwards: {sorted(const)}"
        return out, note
    return _run


RUNNERS = {
    "gx-arf": run_arf,
    "gx-forestdiffusion": run_forestdiffusion,
    "gx-tabfairgdt": run_tabfairgdt,
    "gx-nflow": run_synthcity("nflow"),
    "gx-adsgan": run_synthcity("adsgan"),
    "gx-bayesnet": run_synthcity("bayesian_network"),
    "gx-privbayes": run_synthcity("privbayes"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="gx-* key, see RUNNERS")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=0)
    a, _unknown = ap.parse_known_args()

    apply_env_seed()
    res = {"status": "FAILED", "method_used": a.key, "error_message": ""}
    try:
        import warnings
        warnings.filterwarnings("ignore")
        if a.key not in RUNNERS:
            raise RuntimeError(f"unknown key: {a.key}")
        df = pd.read_csv(a.csv)
        target = df.columns[-1]
        df = df.apply(pd.to_numeric, errors="raise")
        n = len(df) if a.n_samples <= 0 else int(a.n_samples)
        real = Counter(_keys(df.to_numpy()))
        classes = np.unique(df[target])

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            syn, method = RUNNERS[a.key](df, target, n, a.seed)
        finally:
            t_gen = time.perf_counter() - t0
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        syn = pd.DataFrame(syn).reset_index(drop=True)
        if list(syn.columns) != list(df.columns):
            raise RuntimeError(f"{a.key}: columns differ from the input ({list(syn.columns)[:6]}...)")
        if len(syn) == 0:
            raise RuntimeError(f"{a.key}: empty output")
        syn = syn.apply(pd.to_numeric, errors="coerce")
        if not np.all(np.isfinite(syn.to_numpy(dtype=float))):
            raise RuntimeError(f"{a.key}: non-finite values in the output")
        cnt = dict(real)
        n_new = 0
        for k in _keys(syn.to_numpy()):
            if cnt.get(k, 0) > 0:
                cnt[k] -= 1
            else:
                n_new += 1
        if n_new == 0:
            raise RuntimeError(f"{a.key}: all {len(syn)} generated rows are copies of real rows")
        if len(classes) >= 2 and len(np.unique(syn[target])) < 2:
            raise RuntimeError(f"{a.key}: the output contains a single class ({np.unique(syn[target]).tolist()}), the input {len(classes)}")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        syn.to_csv(a.out, index=False)
        res.update({"status": "SUCCESS", "method_used": method, "gen_time_s": round(t_gen, 4), "train_time_s": 0.0,
                    "gen_peak_mem_mb": round(peak / 1e6, 2), "n_new_rows": n_new, "n_rows": len(syn), "error_message": ""})
    except Exception as e:  # noqa: BLE001
        res["error_message"] = f"{type(e).__name__}: {e}"[:600]
        print(json.dumps(res, default=str))
        return 1
    print(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
