"""FLAG (Kong et al., CVPR 2022; Algorithms/FLAG): adversarial augmentation of the node features.

FLAG is a TRAINING method (feature perturbations found by gradient ascent during
training). Here it is used in two steps, to produce a static dataset:
 1. a GIN (modalities/graph/metrics.py) is trained on the train graphs for --epochs epochs with the FLAG procedure
    (initial perturbation uniform in [-step,step], m sign-gradient ascent steps, parameter gradients
    accumulated; as in FLAG/ogb);
 2. for each new graph (a random train graph of the target class) PGD (10 steps of size
    eps/4, projection onto [-eps,eps]) searches for features x + delta that maximise the model loss; structure and
    label stay those of the starting graph.
The code of the FLAG repository (ogb/deep_gcns) is tied to OGB and is not imported: the algorithm is rewritten here.
Declared difference from the paper: the output is a static set of adversarial examples, not a
perturbation regenerated at every training step.
"""
import numpy as np
import torch
import torch.nn.functional as Fn

import gl_common as C


def _batch_inputs(graphs):
    from torch_geometric.data import Batch, Data
    ds = []
    for g in graphs:
        n = g["x"].shape[0]
        deg = torch.log1p(torch.bincount(g["edge_index"][0], minlength=n).float())[:, None]
        ds.append(Data(x=g["x"].float(), deg=deg, edge_index=g["edge_index"], y=torch.tensor([g["y"]])))
    return Batch.from_data_list(ds)


def synth(args, d, train_idx, targets, rng):
    from modalities.graph.metrics import GIN
    dev = C.pick_device(args.device)
    graphs = d["graphs"]
    tr = [graphs[i] for i in train_idx]
    ncls = max(g["y"] for g in graphs[:d["n_orig"]]) + 1
    F = tr[0]["x"].shape[1]
    model = GIN(F + 1, ncls).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    m, step = args.m, args.step
    order = np.arange(len(tr))
    for _ in range(args.epochs):
        rng.shuffle(order)
        model.train()
        for s in range(0, len(order), 32):
            sub = [tr[i] for i in order[s:s + 32]]
            if len(sub) < 2:
                continue
            b = _batch_inputs(sub).to(dev)
            pert = torch.empty_like(b.x).uniform_(-step, step).requires_grad_()
            opt.zero_grad()
            for _k in range(m):
                out = model(torch.cat([b.x + pert, b.deg], 1), b.edge_index, b.batch)
                loss = Fn.cross_entropy(out, b.y) / m
                loss.backward()
                pert.data = pert.data + step * torch.sign(pert.grad.detach())
                pert.grad[:] = 0
            opt.step()
    model.eval()
    by_class = {}
    for g in tr:
        by_class.setdefault(g["y"], []).append(g)
    out = []
    for c in targets:
        g = by_class[c][int(rng.randint(len(by_class[c])))]
        b = _batch_inputs([g]).to(dev)
        delta = torch.empty_like(b.x).uniform_(-args.eps, args.eps)
        for _k in range(10):
            delta.requires_grad_(True)
            # BatchNorm in eval: a single graph is allowed
            loss = Fn.cross_entropy(model(torch.cat([b.x + delta, b.deg], 1), b.edge_index, b.batch), b.y)
            grad, = torch.autograd.grad(loss, delta)
            delta = (delta.detach() + args.eps / 4 * grad.sign()).clamp(-args.eps, args.eps)
        out.append({"x": (b.x + delta).detach().cpu(), "edge_index": g["edge_index"].clone(), "y": c})
    return out


if __name__ == "__main__":
    p = C.parser(__doc__)
    p.add_argument("--m", type=int, default=3, help="ascent steps per batch (FLAG)")
    p.add_argument("--step", type=float, default=1e-2, help="FLAG step size during training")
    p.add_argument("--eps", type=float, default=0.1, help="L-inf radius of the exported perturbation")
    a = p.parse_args()
    C.pick_device(a.device)
    C.run(lambda a: C.execute(a, synth, "flag", "view"), a)
