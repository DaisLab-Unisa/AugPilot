"""uchidalab/time_series_augmentation (Iwana & Uchida, PLOS ONE 2021; Apache-2.0) - ORIGINAL code of
Algorithms/time_series_augmentation/utils/augmentation.py, only the methods that are NOT already in classic.py:
  spawner          SPAWNER (Le Guennec / Kamycki et al.): average of two series of the same class along a broken DTW path
  wdba             weighted DBA (Forestier et al. 2017): medoid + neighbours weighted with weight exp(-d) in the DTW paths
  rgw              random guided warping (Iwana & Uchida): warps the series along the DTW path toward a random prototype of the class
  dgw              discriminative guided warping: prototype chosen with mean intra-class vs extra-class distance + variable slice
Each method produces one variant per series (output = augmented starting series, n_samples default N; if
n_samples != N the starting series are sampled/repeated). Labels (`labels`) are needed; if missing, all the
series are treated as a single class. --epochs/--device ignored (no training).
Note: in the repo spawner and random_guided_warp choose the prototype with `x[np.where(l[choices]==l[i])[0]]`,
i.e. with indices relative to the array `choices` (which lacks i) and not to x: for indices >= i the prototype is the next
neighbour, which may be of another class. The code is not modified; it stands as a limitation of the two methods.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import ALGO, load_npz, minmax_fit, minmax_inv, save_out, seed_all  # noqa: E402
from modalities.worker_utils import std_parser, run_worker  # noqa: E402

METHODS = ("spawner", "wdba", "rgw", "dgw")


def main(a):
    seed_all(a.seed)
    sys.path.insert(0, os.path.join(ALGO, "time_series_augmentation"))
    import utils.augmentation as aug
    x, y = load_npz(a.data)
    N, T, D = x.shape
    if T < 4:
        raise ValueError("series too short")
    z, lo, hi = minmax_fit(x)
    z = z.astype("float64")
    lab = np.zeros(N, dtype=int) if y is None else np.unique(y, return_inverse=True)[1]
    n = a.n_samples or N
    # spawner: verbose=-1 is truthy in the repo and activates a branch with a NameError, so verbose=0 is used
    fn = {"spawner": lambda xx, ll: aug.spawner(xx, ll, verbose=0),
          "wdba": lambda xx, ll: aug.wdba(xx, ll, verbose=-1),
          "rgw": lambda xx, ll: aug.random_guided_warp(xx, ll, verbose=-1),
          "dgw": lambda xx, ll: aug.discriminative_guided_warp(xx, ll, verbose=-1)}[a.method]
    rng = np.random.default_rng(a.seed)
    idx = np.concatenate([rng.permutation(N) for _ in range(int(np.ceil(n / N)))])[:n]
    outs = []
    for s in range(0, n, N):  # blocks of at most N series, each once (the method uses the others as prototypes)
        sel = idx[s:s + N]
        outs.append(fn(z[sel], lab[sel]))
    g = np.concatenate(outs, 0)
    save_out(a.out, minmax_inv(g, lo, hi), None if y is None else y[idx])
    return len(g)


if __name__ == "__main__":
    p = std_parser(__doc__)
    p.add_argument("--method", required=True, choices=METHODS)
    run_worker(main, p.parse_args())
