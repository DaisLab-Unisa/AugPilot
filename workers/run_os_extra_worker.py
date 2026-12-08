#!/usr/bin/env python3
"""Worker for the extra oversamplers (`ov-*` keys, T1 of PIANO_ESPANSIONE.md): oversampling methods that are not in
smote_variants and that the probe of 2026-11-25 installed and ran.

One process per run: reads the two-class CSV (last column = target), applies the method with seed AUG_SEED and writes the
result (original and new rows, as returned by the library) to --out. Last stdout line: JSON with status,
method_used, timings, memory. The same checks as `run_sv_worker.py`: the output must have the same columns, contain original
rows and at least one new row (multiset, 6 decimals); otherwise the run is FAILED. No parameter search:
the configuration declared in `method_used` is used.

Where the packages live: in the environment (`pip install --no-deps -r requirements_os_extra.txt`) or in `envs/os_extra_pkgs`
(folder created with `pip install --target`, or the one given by OS_EXTRA_PKGS); the folder is appended at the END of sys.path, so
whatever is already in the environment always takes precedence. The two methods without a package (Simplicial SMOTE, LEO-CVAE) use the
code in `Algorithms/simplicial-smote-kdd2025` and `Algorithms/LEO-CVAE`, imported by file path (no conflict with the
project's `config.py`) and never modified: defects of third-party code are worked around here, in the wrapper.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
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

for _extra in (os.environ.get("OS_EXTRA_PKGS"), str(_BASE_DIR / "envs" / "os_extra_pkgs")):
    if _extra and Path(_extra).is_dir() and _extra not in sys.path:
        sys.path.append(_extra)  # at the end: what is in the environment wins

SSMOTE_DIR = _BASE_DIR / "Algorithms" / "simplicial-smote-kdd2025"
LEO_DIR = _BASE_DIR / "Algorithms" / "LEO-CVAE"


def _keys(arr: np.ndarray) -> list[tuple]:
    return [tuple(r) for r in np.round(np.asarray(arr, dtype=float), 6)]


def _n_new(real: Counter, out: np.ndarray) -> int:
    """Rows of `out` in excess, as a multiset, with respect to `real` (same logic as run_sv_worker.py)."""
    left = Counter(real)
    new = 0
    for k in _keys(out):
        if left.get(k, 0) > 0:
            left[k] -= 1
        else:
            new += 1
    return new


def _minority(y: np.ndarray):
    c = Counter(y.tolist())
    return min(c, key=lambda k: c[k])


def _two_class(y: np.ndarray, name: str):
    labels = sorted(set(y.tolist()), key=str)
    if len(labels) != 2:
        raise RuntimeError(f"{name} is defined for two classes, the dataset has {len(labels)}")
    return labels


# ---------------------------------------------------------------------------------------------------- wrapper (X, y, seed) -> (Xr, yr, method_used)
def run_svmsmote(X, y, seed):
    from imblearn.over_sampling import SVMSMOTE
    Xr, yr = SVMSMOTE(random_state=seed).fit_resample(X, y)
    return Xr, yr, "imblearn.over_sampling.SVMSMOTE (default parameters)"


def run_gsmote(X, y, seed):
    from imblearn_extra.gsmote import GeometricSMOTE
    Xr, yr = GeometricSMOTE(random_state=seed).fit_resample(X, y)
    return Xr, yr, "imblearn_extra.gsmote.GeometricSMOTE (default parameters)"


def run_gsomo(X, y, seed):
    from imblearn_extra.clover.over_sampling import GeometricSOMO
    Xr, yr = GeometricSOMO(random_state=seed).fit_resample(X, y)
    return Xr, yr, "imblearn_extra.clover.over_sampling.GeometricSOMO (default parameters)"


def run_mgs(X, y, seed):
    from mgs_grf import MGSGRFOverSampler
    try:
        Xr, yr = MGSGRFOverSampler(categorical_features=None, random_state=seed).fit_resample(X, y)
        return Xr, yr, "mgs_grf.MGSGRFOverSampler (categorical_features=None, default K = 2 x number of columns)"
    except ValueError as e:
        if "n_neighbors" not in str(e):
            raise
        # the default K (2 x columns) exceeds the number of minority samples: K = minority - 1, declared in method_used
        k = max(1, min(Counter(y.tolist()).values()) - 1)  # the library uses K + 1 neighbours (the point itself)
        Xr, yr = MGSGRFOverSampler(K=k, categorical_features=None, random_state=seed).fit_resample(X, y)
        return Xr, yr, (f"mgs_grf.MGSGRFOverSampler (categorical_features=None, K={k} = minority - 1: the default K, "
                        f"2 x columns, exceeds the number of minority samples and the library rejects it)")


def run_knnor(X, y, seed):
    import random
    random.seed(seed)       # KNNOR uses the global state of random and numpy
    np.random.seed(seed)
    from knnor import data_augment
    out = data_augment.KNNOR().fit_resample(X, y)  # returns 4 arrays: (X_res, y_res, X_new, y_new)
    return out[0], out[1], "knnor.data_augment.KNNOR (num_nbrs=3, prop_minority=0.5, max_dist=0.5, proportion=1)"


def run_loras(X, y, seed):
    from pyloras import LORAS
    Xr, yr = LORAS(random_state=seed).fit_resample(X, y)
    return Xr, yr, "pyloras.LORAS (default parameters; third-party port)"


def run_prowras(X, y, seed):
    from pyloras import ProWRAS
    Xr, yr = ProWRAS(random_state=seed).fit_resample(X, y)
    return Xr, yr, "pyloras.ProWRAS (default parameters; third-party port)"


def _load_by_path(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, str(file))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_ssmote(X, y, seed):
    import scipy.sparse as sp
    if not hasattr(sp.csr_matrix(np.eye(2)), "A"):
        # scipy >= 1.14 removed `.A` from sparse matrices; the repo uses it (smote.py line 193): it is added in memory,
        # the third-party code is not modified
        sp._base._spbase.A = property(lambda self: self.toarray())
    if str(SSMOTE_DIR) not in sys.path:
        sys.path.append(str(SSMOTE_DIR))
    import ssmote
    labels = _two_class(y, "Simplicial SMOTE")
    mino = _minority(y)
    other = [v for v in labels if v != mino][0]
    y01 = (y == mino).astype(int)  # the repo wants minority = 1
    Xr, y01r = ssmote.SimplicialSMOTE(k=5, p=5, alpha=1.0, random_state=seed).fit_resample(X, y01)
    yr = np.where(np.asarray(y01r) == 1, mino, other)
    return Xr, yr, "ssmote.SimplicialSMOTE (k=5, p=5, alpha=1.0; scipy .A shim in the wrapper)"


def _taei(kind: str, X, y, seed):
    import torch
    from imblearn.over_sampling import SMOTE
    from sklearn.preprocessing import StandardScaler
    from sagemaker_sklearn_extension.contrib.taei import AE, VAE, LatentSpaceOversampler
    _two_class(y, "TAEI")
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    model = (AE if kind == "ae" else VAE)([], [], list(range(X.shape[1])))  # all columns continuous
    base = lambda z, yy: SMOTE(random_state=seed).fit_resample(z, yy)  # noqa: E731
    lso = LatentSpaceOversampler(model, base, device="cpu", random_state=seed)
    Zr, yr = lso.fit_resample(Z, y, validation_ratio=0.2, max_epoch=1000, early_stopping=50)
    new = sc.inverse_transform(np.asarray(Zr, dtype=float)[len(X):])
    return (np.vstack([X, new]), yr,
            f"sagemaker_sklearn_extension.contrib.taei.LatentSpaceOversampler({kind.upper()}, SMOTE in the latent space; "
            f"StandardScaler, max_epoch=1000, early_stopping=50, cpu)")


def run_taei_ae(X, y, seed):
    return _taei("ae", X, y, seed)


def run_taei_vae(X, y, seed):
    return _taei("vae", X, y, seed)


def run_dto(X, y, seed):
    from dtosmote.dto_smote import DTO as _DTO

    class DTO(_DTO):
        # the package stores geometry and dirichlet under other names (order, equal_alpha): with scikit-learn >= 1.3 get_params()
        # fails. Shim in the wrapper, the package is not modified.
        geometry = property(lambda s: s.order)
        dirichlet = property(lambda s: s.equal_alpha)

    _two_class(y, "DTO-SMOTE")
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:  # DTO writes 4 csv files in a folder named after the dataset, in the cwd
        os.chdir(tmp)
        try:
            Xr, yr = DTO("dto_tmp", "solid_angle", 7.5, random_state=seed).fit_resample(X, y)
        finally:
            os.chdir(old)
    return Xr, yr, "dtosmote.dto_smote.DTO (geometry='solid_angle', dirichlet=7.5; get_params shim in the wrapper)"


def run_leo_cvae(X, y, seed):
    import types
    import torch
    import matplotlib
    matplotlib.use("Agg")
    mod = _load_by_path("leo_cvae_repo", LEO_DIR / "src" / "leo_cvae.py")
    labels, yi = np.unique(y, return_inverse=True)
    # the author's default hyperparameters (config.py of the repo)
    cfg = types.SimpleNamespace(DEVICE="cpu", NUM_CLASSES=len(labels), LEO_LATENT_DIM=16, LEO_HIDDEN_DIM=64, LEO_EPOCHS=500,
                                LEO_LEARNING_RATE=1e-3, LEO_WEIGHT_DECAY=1e-5, LEO_BATCH_SIZE=32, LEO_PATIENCE=25,
                                LEO_GAMMA=2.5, LEO_KNN_K=15, LEO_BETA=4, LEO_MIN_KLD=0.1, CATEGORICAL_FEATURES=[])
    np.random.seed(seed)
    torch.manual_seed(seed)
    Xr, yr = mod.apply_leo_cvae(X.astype(np.float32), yi, cfg, fold_idx=0, plot_history=False)
    return np.asarray(Xr, dtype=float), labels[np.asarray(yr, dtype=int)], \
        "LEO-CVAE apply_leo_cvae (author's defaults: 500 epochs, patience 25, latent 16; balances only the internal 80% train split)"


RUNNERS = {
    "ov-svmsmote": run_svmsmote, "ov-geometric-smote": run_gsmote, "ov-g-somo": run_gsomo, "ov-mgs": run_mgs,
    "ov-knnor": run_knnor, "ov-loras": run_loras, "ov-prowras": run_prowras, "ov-simplicial-smote": run_ssmote,
    "ov-taei-ae": run_taei_ae, "ov-taei-vae": run_taei_vae, "ov-dto-smote": run_dto, "ov-leo-cvae": run_leo_cvae,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="ov-* key, see RUNNERS")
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
        feats = list(df.columns[:-1])
        X = df[feats].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        y = df[target].to_numpy()
        if len(np.unique(y)) < 2:
            raise RuntimeError("dataset with a single class: the oversampler is not applicable")
        real = Counter(_keys(X))

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            X_res, y_res, method = RUNNERS[a.key](X, y, a.seed)
        finally:
            t_gen = time.perf_counter() - t0
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        X_res = np.asarray(X_res)
        if X_res.ndim != 2 or X_res.shape[1] != X.shape[1]:
            raise RuntimeError(f"{a.key} returns {X_res.shape[-1]} columns instead of {X.shape[1]}: rows not comparable")
        if not np.all(np.isfinite(X_res)):
            raise RuntimeError(f"{a.key} returns non-finite values")
        n_new = _n_new(real, X_res)
        if len(X_res) - n_new == 0:
            raise RuntimeError(f"{a.key} returns rows in a transformed space: no original row appears in the output")
        if n_new == 0:
            raise RuntimeError(f"{a.key} did not generate new rows: {len(X)} rows in, {len(X_res)} rows out")
        out = pd.DataFrame(X_res, columns=feats)
        out[target] = np.asarray(y_res)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        res.update({"status": "SUCCESS", "method_used": method, "gen_time_s": round(t_gen, 4), "train_time_s": 0.0,
                    "gen_peak_mem_mb": round(peak / 1e6, 2), "n_new_rows": n_new, "error_message": ""})
    except Exception as e:  # noqa: BLE001
        res["error_message"] = f"{type(e).__name__}: {e}"[:600]
        print(json.dumps(res, default=str))
        return 1
    print(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
