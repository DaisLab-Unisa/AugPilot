"""GraphCL-style graph perturbations (Shen-Lab/GraphCL, NeurIPS 2020): dnodes, pedges, subgraph, mask_nodes.

Wrapper of the functions drop_nodes, permute_edges, subgraph, mask_nodes of Algorithms/GraphCL/unsupervised_TU/aug.py
(third-party code, not modified). For each new graph: a train graph of the target class is chosen at random and
perturbed (the GraphCL functions use fixed ratios: 10 % of nodes/edges/features, subgraph = 20 % of the nodes).
Note: the GraphCL functions leave the number of nodes unchanged (the dropped nodes stay isolated) and
permute_edges, in the original code, removes 10 % of the edges but does not add any (idx_add is not used).
"""
import importlib.util
from copy import deepcopy

import numpy as np
import torch

import gl_common as C

METHODS = ["dnodes", "pedges", "subgraph", "mask_nodes"]
FN = {"dnodes": "drop_nodes", "pedges": "permute_edges", "subgraph": "subgraph", "mask_nodes": "mask_nodes"}


def _load_aug():
    f = C.ROOT / "Algorithms" / "GraphCL" / "unsupervised_TU" / "aug.py"
    spec = importlib.util.spec_from_file_location("graphcl_aug", str(f))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def synth(args, d, train_idx, targets, rng):
    aug = _load_aug()
    fn = getattr(aug, FN[args.method])
    by_class = {}
    for i in train_idx:
        by_class.setdefault(d["graphs"][i]["y"], []).append(i)
    out, retries = [], 0
    for c in targets:
        for _ in range(20):
            g = d["graphs"][int(rng.choice(by_class[c]))]
            if g["edge_index"].shape[1] == 0 or g["x"].shape[0] < 2:
                retries += 1
                continue
            data = C.to_pyg(g)
            data.edge_index = g["edge_index"].clone()
            try:
                r = fn(deepcopy(data))
            except Exception:  # noqa: BLE001
                retries += 1
                continue
            out.append(C.make_graph(r.x, r.edge_index, c))
            break
        else:
            raise RuntimeError(f"{args.method}: 20 attempts failed for class {c}")
    C.EXTRA["n_retries"] = retries
    return out


if __name__ == "__main__":
    p = C.parser(__doc__, METHODS, "dnodes")
    a = p.parse_args()
    C.pick_device(a.device)
    C.run(lambda a: C.execute(a, synth, "graphcl_" + a.method, "view"), a)
