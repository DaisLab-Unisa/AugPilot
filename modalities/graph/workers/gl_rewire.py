"""Structural rewiring of whole graphs (graph level, view task): edge_swap, rw_edge_add.

 - edge_swap  : networkx.double_edge_swap on 10% of the edges of a train graph of the target class;
                node degrees stay the same, features and label unchanged. If no swap is possible
                on the chosen graph (tiny or star graphs) another graph of the same class is tried
                (up to 30 attempts, as gl_graphaug): the number of retries is in `n_retries`.
 - rw_edge_add: add_random_walk_edge from EdisonLeeeee/mooon (MIT), uniform walks of length 3 from every node;
                adds edges between the starting node and those 2-3 steps away, keeps all original edges.
Conventions of gl_common: generates only from the graphs of the train split, new graphs at the end, n_orig unchanged.
"""
import numpy as np
import torch

import gl_common as C
import rewire_ops as R

METHODS = ["edge_swap", "rw_edge_add"]
FRAC = 0.1


def synth(args, d, train_idx, targets, rng):
    by_class = {}
    for i in train_idx:
        by_class.setdefault(d["graphs"][i]["y"], []).append(i)
    out, retries, errs = [], 0, {}
    for c in targets:
        for _ in range(30):
            g = d["graphs"][int(rng.choice(by_class[c]))]
            n = g["x"].shape[0]
            if n < 2 or g["edge_index"].shape[1] == 0:
                retries += 1
                continue
            try:
                ei = C.clean_edge_index(g["edge_index"], n)
                if args.method == "edge_swap":
                    e2, _ = R.edge_swap_pairs(ei, n, FRAC, int(rng.randint(0, 2 ** 31 - 1)))
                else:
                    torch.manual_seed(int(rng.randint(0, 2 ** 31 - 1)))
                    e2, _ = R.rw_edge_add_undirected(ei, n, walk_length=3, walks_per_node=1)
            except Exception as e:  # noqa: BLE001
                retries += 1
                msg = f"{type(e).__name__}: {e}"[:160]
                errs[msg] = errs.get(msg, 0) + 1
                continue
            out.append(C.make_graph(g["x"], e2, c))
            break
        else:
            raise RuntimeError(f"{args.method}: 30 attempts failed for class {c} ({errs})")
    C.EXTRA["n_retries"] = retries
    if errs:
        C.EXTRA["retry_reasons"] = errs
    return out


if __name__ == "__main__":
    p = C.parser(__doc__, METHODS, "edge_swap")
    a = p.parse_args()
    C.pick_device(a.device)
    C.run(lambda a: C.execute(a, synth, "rewire_" + a.method, "view"), a)
