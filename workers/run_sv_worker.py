#!/usr/bin/env python3
"""Worker for the smote_variants oversamplers (analyticalmindsltd/smote_variants, MIT).

One process per run: reads the two-class CSV (last column = target), instantiates the given class with
`random_state` = AUG_SEED, calls `sample(X, y)` and writes the result (original and new rows, as returned by the
library) to --out. Last stdout line: JSON with status, method_used, timings.

New rows = rows of the output that exceed, as a multiset (values rounded to 6 decimals), those of the input:
a method that by definition duplicates rows (Stefanowski, MCT) therefore produces new rows (copies); `priv_exact_copy_rate`
in the KB shows them as such. If the library returns a copy of the data (too few minority samples, empty filter,
`return_copies`) or no additional row, the default configuration is FAILED.

Variant with parameters (WP5b): if the default configuration fails, the combinations that the library itself
declares reasonable (`cls.parameter_combinations()`, the same it uses for its own comparison) are tried, in order, until the first
one that produces new rows or until SV_PARAM_BUDGET_S seconds (default 0.8 x SV_TIMEOUT_S). The parameters used stay in
`method_used` and in `sv_params`; a run with parameters different from the default is not presented as the default.
With SV_NO_PARAM_SEARCH=1 only the default is tried (behaviour of the 25-11 benchmark).

The library is imported from the installed package (`pip install --no-deps smote-variants`) or, failing that, from
`Algorithms/smote_variants-master` (the user's unzipped archive).
"""
from __future__ import annotations

import argparse
import json
import logging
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


def _import_sv():
    try:
        import smote_variants as sv  # noqa: WPS433
        return sv
    except ImportError:
        local = _BASE_DIR / "Algorithms" / "smote_variants-master"
        if local.exists():
            sys.path.insert(0, str(local))
            import smote_variants as sv  # noqa: WPS433
            return sv
        raise


class _Reasons(logging.Handler):
    """Collects the reasons for which the library declares that it returns copies of the data."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.msgs: list[str] = []

    def emit(self, record):  # noqa: D401
        m = record.getMessage()
        if "returning copies for" in m:
            self.msgs.append(m.split("returning copies for", 1)[1].strip())


def _keys(arr: np.ndarray) -> list[tuple]:
    return [tuple(r) for r in np.round(np.asarray(arr, dtype=float), 6)]


def _n_new(real: Counter, out: np.ndarray) -> int:
    """Rows of `out` in excess, as a multiset, with respect to `real`."""
    left = Counter(real)
    new = 0
    for k in _keys(out):
        if left.get(k, 0) > 0:
            left[k] -= 1
        else:
            new += 1
    return new


def _one_attempt(sv, class_name: str, params: dict, seed: int, X: np.ndarray, y: np.ndarray, real: Counter,
                 reasons: _Reasons):
    """One configuration: (X_res, y_res, n_new, seconds) or an exception with the reason."""
    reasons.msgs.clear()
    t0 = time.perf_counter()
    sampler = getattr(sv, class_name)(random_state=seed, **params)
    X_res, y_res = sampler.sample(X, y)
    t = time.perf_counter() - t0
    X_res = np.asarray(X_res)
    why = f" (library: {reasons.msgs[-1]})" if reasons.msgs else ""
    if X_res.ndim != 2 or X_res.shape[1] != X.shape[1]:
        raise RuntimeError(
            f"{class_name} returns the data in a space with {X_res.shape[-1]} columns instead of {X.shape[1]} "
            f"(internal dimension reduction): the rows are not comparable with the original ones")
    # methods that transform the space (embedding, feature selection): the rows are comparable with the
    # original ones only if the transformation the method applies to the data is the identity
    tr = getattr(sampler, "preprocessing_transform", None)
    if callable(tr):
        try:
            Xt = np.asarray(tr(X))
            same = Xt.shape == X.shape and np.allclose(Xt, X)
        except Exception:  # noqa: BLE001
            same = True
        if not same:
            raise RuntimeError(f"{class_name} works in a transformed space (preprocessing_transform is not the identity): "
                               f"the rows are not comparable with the original ones")
    n_new = _n_new(real, X_res)
    # if no original row appears in the output, the output is in a transformed space (e.g. Isomap embedding with
    # as many columns as the original): the new rows are not comparable with the original ones
    kept = len(X_res) - n_new
    if kept == 0:
        raise RuntimeError(f"{class_name} returns rows in a transformed space: none of the {len(X)} original rows "
                           f"appears in the output")
    if n_new == 0:
        raise RuntimeError(f"{class_name} did not generate new rows{why}: {len(X)} rows in, {len(X_res)} rows out")
    return X_res, np.asarray(y_res), n_new, t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class_name", required=True, help="name of the smote_variants class, e.g. Borderline_SMOTE1")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=0)
    a, _unknown = ap.parse_known_args()

    apply_env_seed()
    res = {"status": "FAILED", "method_used": f"smote_variants.{a.class_name}", "error_message": ""}
    try:
        import warnings
        warnings.filterwarnings("ignore")
        reasons = _Reasons()
        logging.getLogger("smote_variants").addHandler(reasons)
        logging.getLogger("smote_variants").setLevel(logging.INFO)

        sv = _import_sv()
        df = pd.read_csv(a.csv)
        target = df.columns[-1]
        feats = list(df.columns[:-1])
        X = df[feats].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        y = df[target].to_numpy()
        if len(np.unique(y)) < 2:
            raise RuntimeError("dataset with a single class: the oversampler is not applicable")
        real = Counter(_keys(X))

        timeout = float(os.environ.get("SV_TIMEOUT_S") or 2 * 3600)
        budget = float(os.environ.get("SV_PARAM_BUDGET_S") or 0.8 * timeout)
        search = os.environ.get("SV_NO_PARAM_SEARCH", "") != "1"

        configs = [{}]
        extended_from = 10 ** 9
        if search:
            try:
                combos = getattr(sv, a.class_name).parameter_combinations()
                # first the combinations that generate everything needed (highest proportion): with 0.1 only 10%
                # of the requested rows are generated and the run is not comparable with the default
                configs += sorted((dict(c) for c in combos if dict(c)), key=lambda c: -float(c.get("proportion", 1.0)))
            except Exception:  # noqa: BLE001
                pass
            # extended grid (after the library one): smaller or larger neighbourhood, minimum cluster thresholds.
            # Only parameters that the class declares; proportion 1.0 (generates everything needed). Marked in method_used.
            try:
                declared = set(getattr(sv, a.class_name)(random_state=0).get_params())
            except Exception:  # noqa: BLE001
                declared = set()
            ext = {"n_neighbors": (3, 15, 50), "k": (3, 15), "n_neighbors_min": (3,), "min_samples": (3,), "eps": (0.5, 1.0)}
            for key, values in ext.items():
                if key in declared:
                    configs += [{key: v, "proportion": 1.0} if "proportion" in declared else {key: v} for v in values]
            extended_from = len(configs) - sum(len(v) for k, v in ext.items() if k in declared)

        tracemalloc.start()
        t_start = time.perf_counter()
        first_err, used, tried, out_pack = None, None, 0, None
        for params in configs:
            if tried and time.perf_counter() - t_start > budget:
                break
            tried += 1
            try:
                out_pack = _one_attempt(sv, a.class_name, params, a.seed, X, y, real, reasons)
                used = params
                break
            except Exception as e:  # noqa: BLE001
                if first_err is None:
                    first_err = f"{type(e).__name__}: {e}"
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if out_pack is None:
            extra = f" [tried {tried} configurations, no new row]" if tried > 1 else ""
            raise RuntimeError((first_err or "no attempt") + extra)

        X_res, y_res, n_new, t_gen = out_pack
        out = pd.DataFrame(X_res, columns=feats)
        out[target] = y_res
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        method = f"smote_variants.{a.class_name}"
        res.update({"status": "SUCCESS", "gen_time_s": round(t_gen, 4), "train_time_s": 0.0,
                    "gen_peak_mem_mb": round(peak / 1e6, 2), "n_new_rows": n_new, "error_message": "",
                    "sv_params": json.dumps(used, default=str, sort_keys=True), "sv_configs_tried": tried})
        if used:
            res["method_used"] = method + " " + json.dumps(used, default=str, sort_keys=True) + f" (configuration {tried} {'of the extended grid' if tried > extended_from else 'of the library'}; the default did not generate rows)"
        else:
            res["method_used"] = method
    except Exception as e:  # noqa: BLE001
        res["error_message"] = f"{type(e).__name__}: {e}"[:600]
        print(json.dumps(res, default=str))
        return 1
    print(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
