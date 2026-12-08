"""tsaug (arundo/tsaug 0.2.1, Apache-2.0): four transformations that the catalogue does not have (T3 of PIANO_ESPANSIONE.md).
  convolve   convolution with a Hann window (size 7): smooths the series
  drift      smooth additive drift (max_drift 0.05-0.3 of the amplitude, 3 points): offset that changes slowly over time
  dropout    1 point in 10 (blocks of 2) replaced with the last valid value (ffill): simulates missing values
  quantize   reduction of the amplitude resolution (10, 20 or 30 levels)
One variant per series (one to one): the label is that of the starting series; n_samples default N, if different the
starting series are sampled/repeated. No training; --epochs/--device ignored. tsaug has not been maintained since 2020 and
imports a deprecated SciPy namespace (`scipy.ndimage.filters`): it works with scipy 1.15 (only a DeprecationWarning), scipy<2 is required.
The package lives in envs/ts or in the folder given by TS_EXTRA_PKGS or in envs/ts_extra_pkgs (appended at the end of sys.path).
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import ROOT, load_npz, save_out, seed_all  # noqa: E402
from modalities.worker_utils import std_parser, run_worker  # noqa: E402

for _extra in (os.environ.get("TS_EXTRA_PKGS"), os.path.join(ROOT, "envs", "ts_extra_pkgs")):
    if _extra and os.path.isdir(_extra) and _extra not in sys.path:
        sys.path.append(_extra)

METHODS = ("convolve", "drift", "dropout", "quantize")


def _make(tsaug, method, seed):
    if method == "convolve":
        return tsaug.Convolve(window="hann", size=7, seed=seed)
    if method == "drift":
        return tsaug.Drift(max_drift=(0.05, 0.3), n_drift_points=3, seed=seed)
    if method == "dropout":
        return tsaug.Dropout(p=0.1, size=2, fill="ffill", seed=seed)
    return tsaug.Quantize(n_levels=[10, 20, 30], seed=seed)


def main(a):
    seed_all(a.seed)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    import tsaug
    x, y = load_npz(a.data)
    N = x.shape[0]
    n = a.n_samples or N
    rng = np.random.default_rng(a.seed)
    idx = np.concatenate([rng.permutation(N) for _ in range(int(np.ceil(n / N)))])[:n]
    out = np.asarray(_make(tsaug, a.method, a.seed).augment(np.asarray(x[idx], dtype="float64")))
    if out.shape != x[idx].shape:
        raise ValueError(f"output shape {out.shape} differs from the input shape {x[idx].shape}")
    save_out(a.out, out, None if y is None else y[idx])
    return len(out)


if __name__ == "__main__":
    p = std_parser(__doc__)
    p.add_argument("--method", required=True, choices=METHODS)
    run_worker(main, p.parse_args())
