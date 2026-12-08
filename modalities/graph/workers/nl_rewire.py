"""Views with structural rewiring (node level, view task, kind=node): edge_swap, rw_edge_add.

 - edge_swap  : networkx.double_edge_swap on `p` (default 0.1) of the edges; the degree of every node stays the same,
                features and labels unchanged. If the swaps fail, error (no identical view).
 - rw_edge_add: add_random_walk_edge from EdisonLeeeee/mooon (MIT), uniform walks of length 3 from every node;
                adds edges between the starting node and those 2-3 steps away, keeps all original edges.
Both views have the same size as the original graph (n_orig unchanged).
"""
from nl_common import *  # noqa: F401,F403
from nl_common import parser, seed_all, load_node, save, view_result, run_worker

import rewire_ops as R


def fn(a):
    seed_all(a.seed)
    d = load_node(a.data)
    N = d["x"].shape[0]
    ei = d["edge_index"]
    if a.method == "edge_swap":
        e2, info = R.edge_swap_pairs(ei, N, a.p if a.p is not None else 0.1, a.seed)
    elif a.method == "rw_edge_add":
        e2, info = R.rw_edge_add_undirected(ei, N, walk_length=3, walks_per_node=1)
    else:
        raise ValueError(f"unknown method: {a.method}")
    import sys
    print(f"[nl_rewire] {a.method}: {info}", file=sys.stderr)
    save(a.out, view_result(d, edge_index=e2))
    return 0


if __name__ == "__main__":
    run_worker(fn, parser("Structural rewiring: edge_swap, rw_edge_add (node level)").parse_args())
