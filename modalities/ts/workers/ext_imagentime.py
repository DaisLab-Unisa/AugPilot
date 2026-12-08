"""ImagenTime (Naiman et al., NeurIPS 2024) - ORIGINAL code of Algorithms/ImagenTime
(models.model.ImagenTime, EDM sampler of Karras et al.), diffusion on images obtained with delay embedding.

The worker reproduces the training loop of run_unconditional.py (AdamW lr 1e-4, wd 1e-5, EMA, 128-channel U-Net,
18 sampling steps) without modifying the repo, with these external adaptations:
- the repo lacks the folders `data/data_provider` and `data/long_range` (imported by utils/utils_data.py but
  not used by the unconditional path): the worker registers two empty modules with those names.
- delay/embedding/img_resolution derived from T (8x8 if T<=40, otherwise 16x16); T=24 -> delay 3, embedding 8
  as in the repo's `stocks` config. image channels = D.
- --epochs = passes over the dataset (batch min(128, N)).
The original code uses a hard-coded `.cuda()` in img_to_ts: a GPU is required.
Licence: the repo has no LICENSE; models/networks.py derives from NVIDIA EDM (CC BY-NC-SA 4.0, non-commercial use).
"""
import argparse
import math
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import ALGO, load_npz, minmax_fit, minmax_inv, save_out, seed_all  # noqa: E402
from modalities.worker_utils import std_parser, run_worker  # noqa: E402


def _stub_missing_data_modules():
    for name, attr in (("data.data_provider", None), ("data.data_provider.data_factory", "data_provider"),
                       ("data.long_range", "parse_datasets")):
        m = types.ModuleType(name)
        if attr:
            setattr(m, attr, None)
        sys.modules[name] = m


def main(a):
    import torch
    if not torch.cuda.is_available() or a.device != "cuda":
        raise RuntimeError("ImagenTime: the original code uses .cuda() in img_to_ts: --device cuda is required")
    repo = os.path.join(ALGO, "ImagenTime")
    sys.path.insert(0, repo)
    _stub_missing_data_modules()
    from models.model import ImagenTime
    from models.sampler import DiffusionProcess

    seed_all(a.seed)
    x, _ = load_npz(a.data)
    N, T, D = x.shape
    if T < 8:
        raise ValueError(f"T={T} too short for the 8x8 embedding")
    if T <= 40:
        res, emb = 8, 8
        delay = max(1, math.ceil((T - emb) / 6))
    else:
        res, emb = 16, 16
        delay = max(1, math.ceil((T - emb) / 14))
    z, lo, hi = minmax_fit(x)
    args = argparse.Namespace(
        seed=a.seed, beta1=1e-5, betaT=1e-2, deterministic=False, epochs=a.epochs, batch_size=min(128, N),
        learning_rate=1e-4, weight_decay=1e-5, seq_len=T, use_stft=False, delay=delay, embedding=emb,
        img_resolution=res, input_channels=D, unet_channels=128, ch_mult=[1, 2, 2, 2],
        attn_resolution=[8, 4, 2], diffusion_steps=18, ema=True, ema_warmup=100, device="cuda")
    model = ImagenTime(args=args, device="cuda").to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    xt = torch.tensor(z, dtype=torch.float32)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, args.batch_size):
            xb = xt[perm[i:i + args.batch_size]].to("cuda")
            x_img = model.ts_to_img(xb)
            opt.zero_grad()
            loss, _ = model.loss_fn(x_img)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            model.on_train_batch_end()
    model.eval()
    n = a.n_samples or N
    outs = []
    with torch.no_grad(), model.ema_scope():
        proc = DiffusionProcess(args, model.net, (D, res, res))
        for i in range(0, n, 128):
            b = min(128, n - i)
            model.ts_img.img_shape = None
            # img_shape is needed by img_to_ts: ts_to_img sets it on a batch of real data of the same shape
            model.ts_to_img(xt[:b].to("cuda"))
            img = proc.sampling(sampling_number=b)
            outs.append(model.img_to_ts(img).float().cpu().numpy())
    g = np.concatenate(outs, 0)
    save_out(a.out, minmax_inv(g, lo, hi))
    return len(g)


if __name__ == "__main__":
    run_worker(main, std_parser(__doc__).parse_args())
