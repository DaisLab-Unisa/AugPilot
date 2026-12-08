"""Time-series metrics: evaluate(original_path, generated_path) -> flat dict of numbers.

Inspired by TSGBench (Algorithms/TSGBench/src/evaluation.py, feature_based_measures.py, ds_ps.py),
rewritten in numpy/torch without extra dependencies (own DTW, no pickle).
All metrics are "lower = better" except clf_acc_*.

Returned columns:
  n_orig, n_gen          number of series used (subsampled to max_n)
  MDD                    mean distance between marginal histograms (50 bins) per (time, channel)
  ACD                    autocorrelation difference (lag 1..min(T-1,64)); L2 norm over the lags, mean over the channels
  SD, KD                 |difference| of skewness / kurtosis (excess) per channel, mean
  ED                     (NN) for each generated series, Euclidean distance (over T*D values) from the nearest
                         original series; mean over the generated ones. It is NO LONGER the index-wise pairing of
                         TSGBench: the key stays "ED" but the meaning is "distance from the nearest neighbour"
  DTW                    (NN) like ED but with multivariate DTW (path on squared Euclidean cost, final square root);
                         subsample of at most 500 generated and 500 original series (rng seed 0)
  FD_feat                Frechet distance on simple features (mean, std, ACF1, slope per channel);
                         NOT the C-FID of TSGBench (which uses TS2Vec embeddings)
  DS                     Discriminative score: |acc - 0.5| of a real-vs-generated GRU on the test split (25%)
  PS                     Predictive score (TSTR): MAE of a GRU trained on the generated data that predicts the next
                         step, tested on the original
  PS_trtr                like PS but trained on the original (reference)
  clf_acc_base, clf_acc_aug, clf_acc_delta   only if the original has `labels` and the generated has `labels`:
                         accuracy on a hold-out (30%) of the original of a logistic regression trained
                         on the original-train (base) and on original-train + generated (aug)
Parameters: epochs (DS/PS), default 20 or the environment variable TS_METRIC_EPOCHS; device 'auto'|'cpu'|'cuda'.
"""
import os
import time

import numpy as np


def _load(path):
    z = np.load(path)
    return z["data"].astype("float64"), (z["labels"] if "labels" in z.files else None)


# ------------------------------------------------------------------ feature-based
def mdd(a, b, n_bins=50):
    lo = a.min(axis=0); hi = a.max(axis=0)  # (T,D)
    hi = np.where(hi - lo < 1e-9, lo + 1e-9, hi)
    T, D = lo.shape
    tot = 0.0
    for t in range(T):
        for d in range(D):
            e = np.linspace(lo[t, d], hi[t, d], n_bins + 1)
            ha, _ = np.histogram(np.clip(a[:, t, d], e[0], e[-1]), e, density=True)
            hb, _ = np.histogram(np.clip(b[:, t, d], e[0], e[-1]), e, density=True)
            tot += np.abs(ha - hb).mean()
    return tot / (T * D)


def _acf(x, max_lag):
    N, T, D = x.shape
    xc = x - x.mean(axis=(0, 1), keepdims=True)
    var = (xc ** 2).mean(axis=(0, 1)) + 1e-12
    return np.stack([(xc[:, :-l] * xc[:, l:]).mean(axis=(0, 1)) / var for l in range(1, max_lag + 1)])  # (L,D)


def acd(a, b):
    L = min(a.shape[1] - 1, 64)
    if L < 1:
        return float("nan")
    return float(np.sqrt(((_acf(a, L) - _acf(b, L)) ** 2).sum(0)).mean())


def _moments(x):
    f = x.reshape(-1, x.shape[2])
    m = f.mean(0); s = f.std(0) + 1e-12
    z = (f - m) / s
    return (z ** 3).mean(0), (z ** 4).mean(0) - 3.0


def sd_kd(a, b):
    sa, ka = _moments(a); sb, kb = _moments(b)
    return float(np.abs(sa - sb).mean()), float(np.abs(ka - kb).mean())


# ------------------------------------------------------------------ distances
def ed(a, b):
    """Mean Euclidean distance over PAIRS (series i of a vs series i of b). Not used by evaluate (see ed_nn)."""
    return float(np.linalg.norm(a - b, axis=1).mean())  # norm over time, mean over pairs and channels


def _dtw_pairs(a, b):
    """Batched multivariate DTW, one per pair: cost = squared Euclidean distance between vectors,
    result = sqrt(D[T,T]). a, b: (P,T,D). Returns an array (P,)."""
    P, T, _ = a.shape
    cost = ((a[:, :, None, :] - b[:, None, :, :]) ** 2).sum(-1)  # (P,T,T)
    D = np.full((P, T + 1, T + 1), np.inf); D[:, 0, 0] = 0
    for i in range(1, T + 1):
        for j in range(1, T + 1):
            D[:, i, j] = cost[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j - 1], D[:, i - 1, j]), D[:, i, j - 1])
    return np.sqrt(D[:, T, T])


def dtw(a, b):
    """Mean multivariate DTW over PAIRS (series i of a vs series i of b). Not used by evaluate (see dtw_nn)."""
    return float(_dtw_pairs(a, b).mean())


def ed_nn(gen, real):
    """ED from the nearest neighbour: for each generated series, minimum Euclidean distance (over T*D values) to the
    real series; mean over the generated ones."""
    from scipy.spatial.distance import cdist
    d = cdist(gen.reshape(len(gen), -1), real.reshape(len(real), -1), "euclidean")
    return float(d.min(axis=1).mean())


def dtw_nn(gen, real, pair_budget=2_000_000):
    """DTW from the nearest neighbour: for each generated series, minimum DTW to the real series; mean over the generated ones.
    The pairs are processed in blocks to limit memory (pair_budget = float elements per block)."""
    G = len(gen)
    R, T, D = real.shape
    per_pair = T * T * max(D, 1)
    block = max(1, int(pair_budget // per_pair))  # pairs per block
    mins = np.empty(G)
    for g in range(G):
        best = np.inf
        for s in range(0, R, block):
            r = real[s:s + block]
            vals = _dtw_pairs(np.broadcast_to(gen[g], r.shape), r)
            best = min(best, float(vals.min()))
        mins[g] = best
    return float(mins.mean())


def _feat(x):
    N, T, D = x.shape
    xc = x - x.mean(1, keepdims=True)
    acf1 = (xc[:, :-1] * xc[:, 1:]).mean(1) / (xc.var(1) + 1e-12)
    tt = (np.arange(T) - (T - 1) / 2)[None, :, None]
    slope = (tt * xc).sum(1) / (tt ** 2).sum()
    return np.concatenate([x.mean(1), x.std(1), acf1, slope], axis=1)


def fd_feat(a, b):
    from scipy.linalg import sqrtm
    fa, fb = _feat(a), _feat(b)
    m1, m2 = fa.mean(0), fb.mean(0)
    c1 = np.atleast_2d(np.cov(fa, rowvar=False)); c2 = np.atleast_2d(np.cov(fb, rowvar=False))
    cm = sqrtm(c1 @ c2)
    if np.iscomplexobj(cm):
        cm = cm.real
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * cm))


# ------------------------------------------------------------------ model-based (torch)
def _pick_device(device):
    import torch
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _gru_classifier_score(a, b, epochs, device, seed, hidden=32):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.concatenate([a, b]).astype("float32"); y = np.concatenate([np.ones(len(a)), np.zeros(len(b))]).astype("float32")
    idx = rng.permutation(len(X)); k = int(0.75 * len(X))
    tr, te = idx[:k], idx[k:]

    class Net(nn.Module):
        def __init__(s, d):
            super().__init__(); s.g = nn.GRU(d, hidden, batch_first=True); s.o = nn.Linear(hidden, 1)

        def forward(s, x):
            return s.o(s.g(x)[1][-1]).squeeze(-1)
    net = Net(X.shape[2]).to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3 * 5)
    Xt = torch.tensor(X, device=device); yt = torch.tensor(y, device=device)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        p = torch.tensor(rng.permutation(tr), device=device)
        for s in range(0, len(p), 128):
            bi = p[s:s + 128]
            opt.zero_grad(); lossf(net(Xt[bi]), yt[bi]).backward(); opt.step()
    with torch.no_grad():
        pred = (net(Xt[torch.tensor(te, device=device)]) > 0).float().cpu().numpy()
    return abs(float((pred == y[te]).mean()) - 0.5)


def _gru_predict_mae(train, test, epochs, device, seed, hidden=32):
    """Trains on `train` to predict x[t+1] from x[:t+1]; MAE on `test`."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = train.shape[2]

    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.g = nn.GRU(D, hidden, batch_first=True); s.o = nn.Linear(hidden, D)

        def forward(s, x):
            return s.o(s.g(x)[0])
    net = Net().to(device); opt = torch.optim.Adam(net.parameters(), 5e-3)
    Xtr = torch.tensor(train.astype("float32"), device=device)
    Xte = torch.tensor(test.astype("float32"), device=device)
    for _ in range(epochs):
        p = torch.tensor(rng.permutation(len(Xtr)), device=device)
        for s in range(0, len(p), 128):
            bi = p[s:s + 128]; x = Xtr[bi]
            opt.zero_grad(); nn.functional.l1_loss(net(x[:, :-1]), x[:, 1:]).backward(); opt.step()
    with torch.no_grad():
        return float((net(Xte[:, :-1]) - Xte[:, 1:]).abs().mean())


def _downstream(a, ya, b, yb, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(a)); k = int(0.7 * len(a))
    tr, te = idx[:k], idx[k:]
    fa = a.reshape(len(a), -1); fb = b.reshape(len(b), -1)

    def fit(X, y):
        sc = StandardScaler().fit(X)
        m = LogisticRegression(max_iter=300).fit(sc.transform(X), y)
        return float((m.predict(sc.transform(fa[te])) == ya[te]).mean())
    base = fit(fa[tr], ya[tr])
    aug = fit(np.concatenate([fa[tr], fb]), np.concatenate([ya[tr], yb]))
    return base, aug


def evaluate(original_path, generated_path, epochs=None, device="auto", seed=0, max_n=1000,
             model_based=True, max_dtw_series=500):
    t0 = time.time()
    a, ya = _load(original_path); b, yb = _load(generated_path)
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"incompatible shape: original {a.shape}, generated {b.shape}")
    if not np.isfinite(b).all():
        raise ValueError("the generated data contain non-finite values")
    epochs = int(epochs if epochs is not None else os.environ.get("TS_METRIC_EPOCHS", 20))
    rng = np.random.default_rng(seed)
    ia = np.sort(rng.choice(len(a), min(len(a), max_n), replace=False))
    ib = np.sort(rng.choice(len(b), min(len(b), max_n), replace=False))
    a0, ya0 = a, ya
    a, b = a[ia], b[ib]
    ya = ya[ia] if ya is not None else None
    yb = yb[ib] if yb is not None else None
    res = {"n_orig": len(a), "n_gen": len(b)}
    res["MDD"] = mdd(a, b)
    res["ACD"] = acd(a, b)
    res["SD"], res["KD"] = sd_kd(a, b)
    # ED and DTW are nearest-neighbour distances (generated -> real), not index-wise.
    res["ED"] = ed_nn(b, a)
    rng_nn = np.random.default_rng(0)
    ig = np.sort(rng_nn.choice(len(b), min(len(b), max_dtw_series), replace=False))
    ir = np.sort(rng_nn.choice(len(a), min(len(a), max_dtw_series), replace=False))
    res["DTW"] = dtw_nn(b[ig], a[ir])
    # FD_feat: Frechet on simple features, NOT the C-FID of TSGBench (which uses TS2Vec embeddings, not implemented).
    res["FD_feat"] = fd_feat(a, b)
    if model_based:
        dev = _pick_device(device)
        res["DS"] = _gru_classifier_score(a, b, epochs, dev, seed)
        res["PS"] = _gru_predict_mae(b, a, epochs, dev, seed)
        res["PS_trtr"] = _gru_predict_mae(a, a, epochs, dev, seed)
    if ya is not None and yb is not None and len(np.unique(ya)) > 1:
        base, aug = _downstream(a, ya, b, yb, seed)
        res.update({"clf_acc_base": base, "clf_acc_aug": aug, "clf_acc_delta": aug - base})
    res["metrics_time_s"] = round(time.time() - t0, 2)
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in res.items()}


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("original"); p.add_argument("generated")
    p.add_argument("--epochs", type=int, default=None); p.add_argument("--device", default="auto")
    a = p.parse_args()
    print(json.dumps(evaluate(a.original, a.generated, a.epochs, a.device)))
