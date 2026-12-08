"""SigCWGAN (Ni et al., 2020; arXiv:2006.05421) - ORIGINAL code of Algorithms/Conditional-Sig-Wasserstein-GANs
(lib.algos.sigcwgan.SigCWGAN, SimpleGenerator generator, Sig-W1 loss), with ONE external adaptation only:

- the repo imports `signatory` (C++ extension for torch 1.4, not compilable here). The worker inserts into
  sys.modules a MINIMAL `signatory` module written by us (truncated signature via Chen's relation, in pure torch,
  differentiable; verified on analytic cases). It is not the original signatory code.
- data: the repo trains on sliding windows (p+q) of a single long path. Here the windows are taken
  from every series of the dataset (p=q=3, internal MinMax). Generation: autoregressive, conditioned on the first p steps
  of a real series chosen at random; the output has length T = p steps of the real prefix + (T-p) generated.
  The real prefix is therefore copied: the method is conditional by construction.
- hyperparameters: signature depth 2, mc_size 100, batch 200, hidden 3x50; --epochs = epochs of 50 steps.
The repo has `.cuda()` hard-coded in sample_indices: a GPU is required. No LICENSE file in the repo.
"""
import math
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import ALGO, load_npz, minmax_fit, minmax_inv, save_out, seed_all  # noqa: E402
from modalities.worker_utils import std_parser, run_worker  # noqa: E402


def _install_signatory_shim():
    import torch

    def signature(path, depth, basepoint=False):
        """path (B,L,C) -> (B, C + C^2 + ... + C^depth); levels concatenated, first index = oldest."""
        B, L, C = path.shape
        if basepoint is True:
            path = torch.cat([torch.zeros(B, 1, C, device=path.device, dtype=path.dtype), path], dim=1)
        elif basepoint is not False:
            path = torch.cat([basepoint.reshape(B, 1, C), path], dim=1)
        inc = path[:, 1:] - path[:, :-1]
        S = None
        for t in range(inc.shape[1]):
            d = inc[:, t]
            E = [d]  # E_m = d^{(x)m}/m!
            for m in range(2, depth + 1):
                E.append((E[-1].unsqueeze(2) * d.unsqueeze(1)).reshape(B, -1) / m)
            if S is None:
                S = E
                continue
            new = []
            for k in range(1, depth + 1):
                lvl = S[k - 1] + E[k - 1]
                for j in range(1, k):
                    lvl = lvl + (S[j - 1].unsqueeze(2) * E[k - j - 1].unsqueeze(1)).reshape(B, -1)
                new.append(lvl)
            S = new
        return torch.cat(S, dim=1)

    mod = types.ModuleType("signatory")
    mod.signature = signature
    mod.__doc__ = "minimal shim (pure torch) for SigCWGAN; it is not the signatory package"
    sys.modules["signatory"] = mod


def main(a):
    import torch
    if not torch.cuda.is_available() or a.device != "cuda":
        raise RuntimeError("SigCWGAN: the original code uses .cuda() (sample_indices): --device cuda is required")
    _install_signatory_shim()
    sys.path.insert(0, os.path.join(ALGO, "Conditional-Sig-Wasserstein-GANs"))
    from lib.algos.base import BaseConfig
    from lib.algos.sigcwgan import SigCWGAN, SigCWGANConfig
    from lib.augmentations import SignatureConfig, get_standard_augmentation

    seed_all(a.seed)
    x, _ = load_npz(a.data)
    N, T, D = x.shape
    p = q = 3
    if T < p + q:
        raise ValueError(f"series too short (T={T}) for p+q={p + q}")
    z, lo, hi = minmax_fit(x)
    # sliding windows (p+q) from every series; the 0.5 mean is removed, owing to the repo's scale (Scale(0.2) on the cumsum)
    wins = np.stack([z[:, i:i + p + q] for i in range(T - p - q + 1)], axis=1).reshape(-1, p + q, D)
    rng = np.random.default_rng(a.seed)
    if len(wins) > 20000:
        wins = wins[rng.choice(len(wins), 20000, replace=False)]
    mu = wins.mean(axis=(0, 1), keepdims=True)
    dev = "cuda:0"
    xr = torch.tensor(wins - mu, dtype=torch.float32, device=dev)
    sc = get_standard_augmentation(0.2)
    cfg = SigCWGANConfig(mc_size=100, sig_config_past=SignatureConfig(depth=2, augmentations=sc),
                         sig_config_future=SignatureConfig(depth=2, augmentations=sc))
    base = BaseConfig(seed=a.seed, batch_size=200, device=dev, p=p, q=q, hidden_dims=3 * (50,),
                      total_steps=max(1, a.epochs * 50), mc_samples=1000)
    algo = SigCWGAN(base_config=base, config=cfg, x_real=xr)
    algo.fit()
    n = a.n_samples or N
    idx = rng.choice(N, n, replace=True)
    prefix = torch.tensor(z[idx, :p] - mu, dtype=torch.float32, device=dev)
    algo.G.eval()
    with torch.no_grad():
        fut = algo.G.sample(T - p, prefix)
    g = torch.cat([prefix, fut], dim=1).cpu().numpy() + mu
    save_out(a.out, minmax_inv(g, lo, hi))
    return len(g)


if __name__ == "__main__":
    run_worker(main, std_parser(__doc__).parse_args())
