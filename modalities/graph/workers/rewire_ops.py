"""Structural operations shared by nl_rewire.py (node level) and gl_rewire.py (graph level).

 - edge_swap_pairs: degree-preserving rewiring (networkx.double_edge_swap, BSD-3-Clause, NetworkX Developers).
 - add_random_walk_edge: copied from EdisonLeeeee/mooon (mooon/functional.py, commit 1adf673ac1), see below.

No dependency on torch_cluster or pyg-lib: the random walk is a uniform walk in pure torch
(same output (n_id, e_id) as torch_cluster.random_walk with p = q = 1). This one is always used, even where
torch_cluster is available, so that the run is identical on every machine.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------------------------------------------
# degree-preserving rewiring
# ---------------------------------------------------------------------------------------------------------------
def pair_keys(ei: Tensor, n: int) -> Tensor:
    """Keys u*n+v of the undirected edges (u<v), without self-loops, unique."""
    ei = ei.long()
    m = ei[0] != ei[1]
    u = torch.minimum(ei[0][m], ei[1][m])
    v = torch.maximum(ei[0][m], ei[1][m])
    return torch.unique(u * n + v)


def nx_from_edge_index(ei: Tensor, n: int):
    """Undirected graph with ALL n nodes (isolated ones stay) and the edges without self-loops."""
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(n))
    k = pair_keys(ei, n)
    G.add_edges_from(zip((k // n).tolist(), (k % n).tolist()))
    return G


def edge_index_from_nx(G) -> Tensor:
    """Symmetric edge_index (both directions) from the edges of G."""
    e = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
    t = torch.from_numpy(e).t().contiguous()
    return torch.cat([t, t.flip(0)], 1)


def edge_swap_pairs(ei: Tensor, n: int, frac: float, seed: int) -> Tuple[Tensor, dict]:
    """double_edge_swap on `frac` of the edges (undirected pairs). The degree of every node stays the same.

    If the requested swaps do not succeed within max_tries (NetworkXAlgorithmError, typical of very small
    or star graphs) it retries on a copy with half the swaps, down to 1. If not even one swap is possible
    it raises RuntimeError: the caller decides (at graph level it tries another source graph).
    Returns (symmetric edge_index, info)."""
    import networkx as nx
    G0 = nx_from_edge_index(ei, n)
    m = G0.number_of_edges()
    if m < 2 or n < 4:
        raise RuntimeError(f"edge_swap impossible: {n} nodes, {m} edges (at least 4 nodes and 2 edges are needed)")
    want = max(1, int(frac * m))
    nswap = want
    last = None
    while nswap >= 1:
        G = G0.copy()
        try:
            nx.double_edge_swap(G, nswap=nswap, max_tries=nswap * 100, seed=int(seed))
            deg0 = np.array([G0.degree(i) for i in range(n)])
            deg1 = np.array([G.degree(i) for i in range(n)])
            assert (deg0 == deg1).all(), "double_edge_swap did not preserve the degrees"
            return edge_index_from_nx(G), {"nswap_requested": want, "nswap_done": nswap, "edges": m}
        except nx.NetworkXAlgorithmError as e:
            last = e
            nswap //= 2
    raise RuntimeError(f"edge_swap: no swap possible ({type(last).__name__}: {last})")


# ---------------------------------------------------------------------------------------------------------------
# Codice copiato da EdisonLeeeee/mooon (MIT License, Copyright (c) 2022 Jintang Li, Sun Yat-sen University)
# mooon/functional.py: add_random_walk_edge. Changes with respect to the original:
#  1. with PyG >= 2.5 sort_edge_index always returns the tuple (edge_index, edge_attr): one line unpacks it;
#  2. torch_cluster.random_walk replaced by _pure_random_walk (pure torch).
# ---------------------------------------------------------------------------------------------------------------
from torch_geometric.utils import degree, sort_edge_index  # noqa: E402
from torch_geometric.utils.num_nodes import maybe_num_nodes  # noqa: E402


def _pure_random_walk(rowptr, col, start, walk_length, p, q):
    """Uniform random walk (p=q=1) in pure torch, same output as torch_cluster.random_walk (n_id, e_id).
    A node without neighbours stays put (as in torch_cluster)."""
    cur = start.long()
    walks = [cur]
    ncol = col.numel()
    for _ in range(int(walk_length)):
        deg = rowptr[cur + 1] - rowptr[cur]
        r = (torch.rand(cur.numel()) * deg).long()
        r = torch.minimum(r, (deg - 1).clamp(min=0))
        idx = (rowptr[cur] + r).clamp(max=max(ncol - 1, 0))
        nxt = torch.where(deg > 0, col[idx], cur) if ncol else cur
        walks.append(nxt)
        cur = nxt
    return torch.stack(walks, 1), None


random_walk = _pure_random_walk


def add_random_walk_edge(
    edge_index: Tensor,
    edge_weight: Optional[Tensor] = None,
    start: Optional[Tensor] = None,
    walks_per_node: int = 1,
    walk_length: int = 3,
    skip_first: bool = True,
    num_nodes: Optional[int] = None,
    is_sorted: bool = False,
    training: bool = True,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Adds edges and corresponding edge weights based on random walks.

    Copied from EdisonLeeeee/mooon, mooon/functional.py (MIT License, Copyright (c) 2022 Jintang Li,
    Sun Yat-sen University). Modified: PyG >= 2.5 tuple fix for sort_edge_index, pure-torch random walk.
    """
    if random_walk is None:
        raise ImportError('`add_random_walk_edge` requires `torch-cluster`.')

    if not training:
        return edge_index, edge_weight

    num_nodes = maybe_num_nodes(edge_index, num_nodes)

    if not is_sorted:
        edge_index = sort_edge_index(edge_index, edge_weight,
                                     num_nodes=num_nodes)
        # MODIFIED: PyG >= 2.5 always returns the tuple (edge_index, edge_attr)
        if isinstance(edge_index, tuple):
            edge_index, edge_weight = edge_index

    row, col = edge_index
    device = edge_index.device

    if start is None:
        num_nodes = maybe_num_nodes(edge_index, num_nodes)
        start = torch.arange(num_nodes, device=device)
    elif start.dtype == torch.bool:
        start = start.nonzero().view(-1)

    start = start.repeat(walks_per_node)
    deg = degree(row, num_nodes=num_nodes)
    rowptr = row.new_zeros(num_nodes + 1)
    torch.cumsum(deg, 0, out=rowptr[1:])
    p = q = 1.0
    walks = random_walk(rowptr, col, start, walk_length, p, q)[0]

    if skip_first:
        assert walk_length > 1
        rw_row = walks[:, [0]].repeat(1, walk_length - 1)
        rw_col = walks[:, 2:]
    else:
        rw_row = walks[:, [0]].repeat(1, walk_length)
        rw_col = walks[:, 1:]

    aug_edge_index = torch.stack([rw_row, rw_col]).view(2, -1).contiguous()
    # filter self-loops
    mask = aug_edge_index[0] != aug_edge_index[1]
    aug_edge_index = aug_edge_index[:, mask]
    edge_index = torch.cat([edge_index, aug_edge_index], dim=1)

    if edge_weight is not None:
        assert edge_weight.ndim == 1
        aug_edge_weight = 1. / torch.arange(
            int(skip_first) + 1, walk_length + 1, dtype=torch.float,
            device=device)
        aug_edge_weight = aug_edge_weight.repeat(start.size(0))[mask]
        edge_weight = torch.cat([edge_weight, aug_edge_weight])

    return edge_index, edge_weight


def rw_edge_add_undirected(ei: Tensor, n: int, walk_length: int = 3, walks_per_node: int = 1) -> Tuple[Tensor, dict]:
    """Adds edges between the starting node (all nodes) and those 2..walk_length steps away (uniform walk).
    Additive: all original edges stay. Undirected output (both directions), without self-loops
    or duplicates."""
    from torch_geometric.utils import to_undirected
    ei = ei.long()
    new_ei, _ = add_random_walk_edge(ei, None, None, walks_per_node=walks_per_node, walk_length=walk_length,
                                     skip_first=True, num_nodes=n)
    sym = to_undirected(new_ei, num_nodes=n)
    sym = sym[:, sym[0] != sym[1]].long().contiguous()
    k0, k1 = pair_keys(ei, n), pair_keys(sym, n)
    return sym, {"orig_pairs": int(k0.numel()), "pairs_out": int(k1.numel()),
                 "new_pairs": int(k1.numel() - torch.isin(k0, k1).sum())}
