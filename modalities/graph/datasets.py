"""Graph datasets (must be run in the envs/graph environment: torch_geometric is required).

Format of the .pt file (torch.save of a dict), both for the input and for the output of the workers:
 - node-level:  {"kind": "node", "x": FloatTensor[N,F], "edge_index": LongTensor[2,E], "y": LongTensor[N],
                 "train_mask","val_mask","test_mask": BoolTensor[N], "n_orig": N_original}
 - graph-level: {"kind": "graph", "graphs": [{"x","edge_index","y": int}, ...], "n_orig": original number}
Output of an oversampling algorithm: original dataset + synthetic elements appended at the end ("n_orig" unchanged).
Output of a "view" algorithm: same size, perturbed graph ("n_orig" = N).
resolve(name) -> path of the .pt in datasets_graph/ (created from PyG on first use: network access is needed).

Base datasets
 - node (Planetoid): cora, citeseer, pubmed.
 - node (Amazon, split created here): amazon-photo (7650 nodes, 8 classes), amazon-computers (13752 nodes, 10 classes).
   The package has no masks: 20 nodes per class in train, 30 per class in val, the rest in test (seed 0).
 - graph (TUDataset): mutag (188 graphs, 2 classes), proteins (1113, 2), enzymes (600, 6), imdb-binary (1000, 2),
   imdb-multi (1500, 3), nci1 (4110, 2), ptc_mr (344, 2), dd (1178, 2; large graphs, ~284 nodes on average),
   collab (5000, 3; dense graphs). The TU datasets without node features (IMDB, COLLAB) get x = 1 (a column of ones).

Imbalanced variants, to try oversampling (suffix "_imb", for every base dataset, e.g. mutag_imb, cora_imb):
 - graph-level: the classes are sorted by decreasing size (ties: increasing class index); the class
   of rank k (out of C classes) keeps the fraction RHO**(k/(C-1)) of its graphs, with RHO = 0.2 (the largest
   100 %, the smallest 20 %). The kept graphs are chosen at random with seed 0, original order preserved.
   MUTAG example: class 1 (125 graphs) kept whole, class 0 (63 graphs) reduced to 13.
 - node-level: same scheme applied to the TRAIN masks only: the class of rank k keeps
   ceil(n_train_k * RHO**(k/(C-1))) train nodes (chosen at random, seed 0); the other nodes leave train_mask
   (they stay in the graph, not in val/test). The graph does not change.

Fixed split of the graphs (graph-level), used by workers and metrics: graph_split(y) -> (train_idx, test_idx), 70/30
stratified, seed 0 independent of the algorithm seed. The workers generate only from train graphs, so no synthetic
graph derives from a test graph.
"""
from pathlib import Path
import subprocess, sys

DIR = Path(__file__).resolve().parents[2] / "datasets_graph"
NODE = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
AMAZON = {"amazon-photo": "Photo", "amazon-computers": "Computers"}
GRAPH = {"mutag": "MUTAG", "proteins": "PROTEINS", "enzymes": "ENZYMES", "imdb-binary": "IMDB-BINARY",
         "imdb-multi": "IMDB-MULTI", "nci1": "NCI1", "ptc_mr": "PTC_MR", "dd": "DD", "collab": "COLLAB"}
RHO = 0.2
TEST_FRAC = 0.3


def graph_split(y, seed: int = 0, test_frac: float = TEST_FRAC):
    """Stratified split of the graphs: returns (train_idx, test_idx) as sorted lists of int."""
    import numpy as np
    y = np.asarray(list(y))
    rng = np.random.RandomState(seed)
    tr, te = [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(round(len(idx) * test_frac))
        if len(idx) >= 2:
            n_te = min(max(n_te, 1), len(idx) - 1)
        te += idx[:n_te].tolist()
        tr += idx[n_te:].tolist()
    return sorted(int(i) for i in tr), sorted(int(i) for i in te)


def _class_keep_fraction(counts: dict) -> dict:
    order = sorted(counts, key=lambda c: (-counts[c], c))
    C = len(order)
    return {c: (RHO ** (k / (C - 1)) if C > 1 else 1.0) for k, c in enumerate(order)}


def _imbalance(d: dict) -> dict:
    import numpy as np, torch, math
    rng = np.random.RandomState(0)
    if d["kind"] == "graph":
        ys = np.array([g["y"] for g in d["graphs"]])
        counts = {int(c): int((ys == c).sum()) for c in set(ys.tolist())}
        frac = _class_keep_fraction(counts)
        keep = []
        for c in sorted(counts):
            idx = np.where(ys == c)[0]
            k = max(2, int(round(len(idx) * frac[c])))
            keep += rng.choice(idx, size=min(k, len(idx)), replace=False).tolist()
        keep = sorted(keep)
        gs = [d["graphs"][i] for i in keep]
        return {"kind": "graph", "graphs": gs, "n_orig": len(gs)}
    y = d["y"].numpy()
    tm = d["train_mask"].numpy().copy()
    counts = {int(c): int(((y == c) & tm).sum()) for c in set(y.tolist())}
    frac = _class_keep_fraction(counts)
    new = np.zeros_like(tm)
    for c in counts:
        idx = np.where((y == c) & tm)[0]
        k = max(1, math.ceil(len(idx) * frac[c]))
        new[rng.choice(idx, size=min(k, len(idx)), replace=False)] = True
    out = dict(d)
    out["train_mask"] = torch.from_numpy(new)
    return out


def build(name: str, out: Path) -> None:
    import torch
    key = name.lower()
    if key.endswith("_imb"):
        base = torch.load(resolve(key[:-4]), weights_only=False)
        torch.save(_imbalance(base), out)
    elif key in NODE:
        from torch_geometric.datasets import Planetoid
        d = Planetoid(str(DIR / "raw"), NODE[key])[0]
        torch.save({"kind": "node", "x": d.x, "edge_index": d.edge_index, "y": d.y, "train_mask": d.train_mask,
                    "val_mask": d.val_mask, "test_mask": d.test_mask, "n_orig": int(d.num_nodes)}, out)
    elif key in AMAZON:
        from torch_geometric.datasets import Amazon
        d = Amazon(str(DIR / "raw"), AMAZON[key])[0]
        g = torch.Generator().manual_seed(0)
        N = d.num_nodes
        tr = torch.zeros(N, dtype=torch.bool)
        va = torch.zeros(N, dtype=torch.bool)
        for c in d.y.unique().tolist():
            idx = (d.y == c).nonzero().view(-1)
            idx = idx[torch.randperm(len(idx), generator=g)]
            tr[idx[:20]] = True
            va[idx[20:50]] = True
        te = ~(tr | va)
        torch.save({"kind": "node", "x": d.x, "edge_index": d.edge_index, "y": d.y, "train_mask": tr,
                    "val_mask": va, "test_mask": te, "n_orig": int(N)}, out)
    elif key in GRAPH:
        from torch_geometric.datasets import TUDataset
        ds = TUDataset(str(DIR / "raw"), GRAPH[key], use_node_attr=True)
        gs = []
        for g in ds:
            x = g.x if g.x is not None else torch.ones(g.num_nodes, 1)
            gs.append({"x": x, "edge_index": g.edge_index, "y": int(g.y)})
        torch.save({"kind": "graph", "graphs": gs, "n_orig": len(gs)}, out)
    else:
        raise FileNotFoundError(f"unknown graph dataset '{name}'")


def resolve(name: str) -> str:
    p = Path(name)
    if p.exists():
        return str(p)
    DIR.mkdir(exist_ok=True)
    f = DIR / f"{name.lower()}.pt"
    if not f.exists():
        root = Path(__file__).resolve().parents[2]
        py = root / "envs/graph/Scripts/python.exe"
        r = subprocess.run([str(py if py.exists() else sys.executable), "-c",
                            f"from modalities.graph.datasets import build; from pathlib import Path; build({name!r}, Path({str(f)!r}))"],
                           cwd=str(root), capture_output=True, text=True)
        if r.returncode != 0 or not f.exists():
            raise RuntimeError(f"failed to create dataset {name}: {r.stderr[-500:]}")
    return str(f)
