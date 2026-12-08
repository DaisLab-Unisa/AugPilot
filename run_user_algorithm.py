"""Runs an algorithm supplied by the user (the user confirmed it in the interface) on tabular, time-series or graph datasets.

The algorithm folder must contain augment.py with, depending on the modality,
    tabular  def augment(df, label_col, n_new, seed)  ->  pandas.DataFrame with n_new new rows and the same columns as df
    ts       def augment(X, y, n_new, seed)           ->  (X_new, y_new): X_new of shape (n_new, T, D) like X (N, T, D);
                                                          y_new labels of the new series, or None when y is None
    graph    def augment(data, n_new, seed)           ->  the same dict as data with the new nodes (node level: x, edge_index,
                                                          y appended, n_orig unchanged) or the new graphs (graph level:
                                                          data["graphs"] extended); generate only from data["train_idx"]
Each run happens in a child process through assistant/kb/sandbox.py: in Docker without network when the algorithm has its
image, otherwise on this computer, NOT sandboxed (column `sandbox`), with only the environment variables it needs, a
temporary working folder and limits on memory, CPU time, wall time and output size. Nothing of the user's code is
imported by this process. Outputs and result columns are those of the other runs of the modality, so evaluation and the
knowledge base read them like any other run. With --record the runs (and, for tabular data, their evaluation) are added to
the knowledge base overlay kb_user/user_runs.jsonl.

    python run_user_algorithm.py --algorithm KEY --algo-dir DIR [--modality tabular|ts|graph] --datasets d1 d2
        [--datasets-dir DIR] --augmented-dir DIR --results-dir DIR [--seeds 0 1 2] [--python VENV_PYTHON] [--image IMAGE]
        [--record --evaluation-dir DIR]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TIMEOUT_S = 900
COLS = ["timestamp", "algorithm", "dataset", "status", "total_time_s", "train_time_s", "gen_time_s", "train_peak_mem_mb",
        "gen_peak_mem_mb", "total_mem_peak_mb", "rss_delta_mb", "train_gpu_peak_mb", "gen_gpu_peak_mb", "n_orig", "n_augmented",
        "output_path", "method_used", "error_message", "seed", "sandbox"]
EXT = {"tabular": ".csv", "ts": ".npz", "graph": ".pt"}


# ------------------------------------------------------------------ child: the only place where the user's code runs
def child(modality: str, algo_dir: str, src: str, out: str, label: str, n_new: int, seed: int) -> int:
    spec = importlib.util.spec_from_file_location("user_augment", Path(algo_dir) / "augment.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, algo_dir)
    spec.loader.exec_module(mod)
    if modality == "tabular":
        import pandas as pd
        df = pd.read_csv(src)
        new = mod.augment(df.copy(), label, n_new, seed)
        if not isinstance(new, pd.DataFrame) or list(new.columns) != list(df.columns) or len(new) == 0:
            raise ValueError("augment() must return a non-empty DataFrame with the same columns as the input")
        new.to_csv(out, index=False)
    elif modality == "ts":
        import numpy as np
        z = np.load(src)
        X, y = z["data"], (z["labels"] if "labels" in z.files else None)
        res = mod.augment(X.copy(), None if y is None else y.copy(), n_new, seed)
        if not isinstance(res, tuple) or len(res) != 2:
            raise ValueError("augment() must return (X_new, y_new)")
        Xn = np.asarray(res[0], dtype=np.float32)
        if Xn.ndim != 3 or Xn.shape[1:] != X.shape[1:] or len(Xn) == 0 or not np.isfinite(Xn).all():
            raise ValueError(f"X_new must be a finite array of shape (n, {X.shape[1]}, {X.shape[2]})")
        if res[1] is None:
            np.savez(out, data=Xn)
        else:
            yn = np.asarray(res[1])
            if len(yn) != len(Xn):
                raise ValueError("y_new must have one label per new series")
            np.savez(out, data=Xn, labels=yn)
    elif modality == "graph":
        import torch
        d = torch.load(src, weights_only=False)
        res = mod.augment(dict(d), n_new, seed)
        if not isinstance(res, dict) or res.get("kind") != d.get("kind"):
            raise ValueError("augment() must return the same kind of dict it received")
        if d.get("kind") == "graph":
            if len(res.get("graphs") or []) < len(d["graphs"]):
                raise ValueError("augment() must keep the original graphs and append the new ones")
        elif int(res["x"].shape[0]) < int(d["x"].shape[0]) or int(res.get("n_orig", -1)) != int(d["n_orig"]):
            raise ValueError("augment() must keep the original nodes (n_orig unchanged) and append the new ones")
        res.pop("train_idx", None)
        torch.save(res, out)
    else:
        raise ValueError(f"unknown modality {modality!r}")
    return 0


# ------------------------------------------------------------------ parent
def find_dataset(name: str, dirs, ext: str) -> Path:
    for d in dirs:
        p = Path(d) / f"{name}{ext}"
        if d and p.is_file():
            return p
    raise FileNotFoundError(f"dataset {name!r} not found")


def plan(modality: str, src: Path, n_samples: int, tmp: Path):
    """(label, n_new, n_orig) for a dataset; for graph-level data also writes the training split next to the copy."""
    if modality == "tabular":
        import pandas as pd
        df = pd.read_csv(src)
        label = str(df.columns[-1])
        c = df[label].value_counts()
        return label, n_samples or max(int(c.max() - c.min()), 1), len(df)
    if modality == "ts":
        import numpy as np
        z = np.load(src)
        n = len(z["data"])
        return "", n_samples or n, n          # as the catalog workers: as many new series as the original ones
    import torch
    from collections import Counter
    d = torch.load(src, weights_only=False)
    if d.get("kind") == "graph":
        from modalities.graph.datasets import graph_split
        tr, _ = graph_split([int(g["y"]) for g in d["graphs"]])
        d["train_idx"] = tr
        torch.save(d, src)                     # the copy in the run's folder, not the dataset
        c = Counter(int(d["graphs"][i]["y"]) for i in tr)
        return "", n_samples or (max(c.values()) - min(c.values())) or len(tr), len(d["graphs"])
    ys = d["y"][d["train_mask"]] if "train_mask" in d else d["y"]
    c = Counter(int(v) for v in ys.tolist())
    return "", n_samples or (max(c.values()) - min(c.values())) or len(ys), int(d["n_orig"])


def run_one(a, ds: str, seed: int, how: str):
    from assistant.kb import sandbox
    ext = EXT[a.modality]
    dirs = [a.datasets_dir] + {"tabular": [ROOT / "datasets_tabular", ROOT / "datasets"], "ts": [ROOT / "datasets_ts", ROOT / "datasets_user_ts"],
                               "graph": [ROOT / "datasets_graph"]}[a.modality]
    src = find_dataset(ds, dirs, ext)
    tmp = Path(tempfile.mkdtemp(prefix="augpilot_user_"))
    try:
        for s in ("data", "out", "work", "home"):
            (tmp / s).mkdir()
        data = tmp / "data" / src.name
        shutil.copy2(src, data)
        label, n_new, n_orig = plan(a.modality, data, a.n_samples, tmp)
        out = tmp / "out" / f"new{ext}"
        if how == "docker":
            cmd = sandbox.docker_cmd(a.image, {str(Path(a.algo_dir)): "/algo", str(tmp / "data"): "/data", str(tmp / "out"): "/out:rw",
                                               str(Path(__file__).resolve()): "/runner/run_user_algorithm.py"},
                                     ["python", "/runner/run_user_algorithm.py", "--child", a.modality, "/algo", f"/data/{src.name}",
                                      f"/out/new{ext}", label, str(n_new), str(seed)], mem_mb=a.mem_mb)
            env = None
        else:
            cmd = [a.python or sys.executable, str(Path(__file__).resolve()), "--child", a.modality, str(Path(a.algo_dir).resolve()),
                   str(data), str(out), label, str(n_new), str(seed)]
            env = sandbox.child_env(tmp / "home")
        r = sandbox.run(cmd, cwd=tmp / "work", env=env, timeout=a.timeout, mem_mb=a.mem_mb, sandbox=how if how == "docker" else "none")
        if r.killed:
            raise RuntimeError(r.killed)
        if r.returncode != 0:
            t = (r.stderr or r.stdout).strip()
            raise RuntimeError(t.splitlines()[-1][:300] if t else f"exit code {r.returncode}")
        sandbox.check_output(out)
        sub = Path(a.augmented_dir) / (f"seed{seed}" if len(a.seeds) > 1 else "")
        final = (sub / a.algorithm / f"{ds}_augmented.csv") if a.modality == "tabular" else (sub / f"{ds}__{a.algorithm}{ext}")
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, final)
        return src, final, n_orig, r, how, n_new
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def evaluate_tabular(a, ds: str, seed: int) -> dict:
    """Runs evaluate_metrics.py on the output of one seed and returns {metric: value}."""
    import pandas as pd
    sub = Path(a.augmented_dir) / (f"seed{seed}" if len(a.seeds) > 1 else "")
    ev = Path(a.evaluation_dir) / f"seed{seed}"
    cmd = [sys.executable, str(ROOT / "evaluate_metrics.py"), "--dataset", ds, "--algorithms", a.algorithm,
           "--augmented_dir", str(sub), "--output_dir", str(ev)]
    if a.datasets_dir:
        cmd += ["--datasets_dir", a.datasets_dir]
    subprocess.run(cmd, cwd=str(ROOT), capture_output=True, timeout=3600)
    vals = {}
    for kind in ("fidelity", "diversity"):
        for f in sorted((ev / kind).glob(f"{kind}_*.csv")):
            d = pd.read_csv(f).rename(columns={"Algoritmo": "Algorithm"})  # older CSVs
            if "Algorithm" not in d or "Dataset" not in d:
                continue
            d = d[(d["Algorithm"].astype(str).str.lower() == a.algorithm) & (d["Dataset"].astype(str) == ds)]
            for c, v in (d.iloc[-1].items() if len(d) else []):
                if c not in ("Dataset", "Algorithm", "File") and isinstance(v, (int, float)) and v == v:
                    vals[c] = float(v)
    return vals


def record(a, rows) -> int:
    """Adds the runs to kb_user/user_runs.jsonl with the metric columns the benchmark also has."""
    from assistant.kb import user_store
    from assistant.kb.store import canon, load_kb
    kb = load_kb()
    cols = set(kb.bench.columns) if kb is not None else set()
    out = []
    for r in rows:
        x = {"id": f"user|{a.modality}|{a.algorithm}|{canon(r['dataset'])}|{r['seed']}", "modality": a.modality, "dataset": canon(r["dataset"]),
             "algorithm": a.algorithm, "seed": int(r["seed"]), "epochs": 0, "status": r["status"],
             "total_time_s": r.get("total_time_s") or r.get("time_s"), "started": r.get("timestamp", "")}
        for c, v in (r.get("_metrics") or {}).items():
            k = f"fd_{c}" if f"fd_{c}" in cols else (c if c in cols else None)
            if k:
                x[k] = v
        out.append(x)
    return user_store.add_runs(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=7, metavar=("MODALITY", "ALGO_DIR", "SRC", "OUT", "LABEL", "N_NEW", "SEED"))
    ap.add_argument("--algorithm")
    ap.add_argument("--algo-dir")
    ap.add_argument("--modality", default="tabular", choices=list(EXT))
    ap.add_argument("--datasets", nargs="+", default=[])
    ap.add_argument("--datasets-dir", default="")
    ap.add_argument("--augmented-dir")
    ap.add_argument("--results-dir")
    ap.add_argument("--n-samples", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S)
    ap.add_argument("--mem-mb", type=int, default=4096)
    ap.add_argument("--python", default="", help="interpreter of the algorithm's own environment (kb_user/envs/<key>)")
    ap.add_argument("--image", default="", help="Docker image of the algorithm; used only when Docker answers")
    ap.add_argument("--record", action="store_true", help="add the runs (and their evaluation) to kb_user/user_runs.jsonl")
    ap.add_argument("--evaluation-dir", default="")
    a = ap.parse_args(argv)
    if a.child:
        c = a.child
        return child(c[0], c[1], c[2], c[3], c[4], int(c[5]), int(c[6]))
    sys.path.insert(0, str(ROOT))
    from assistant.kb import sandbox
    how = sandbox.mode(a.image)          # decided once: a failed run is labelled with the sandbox it really ran in
    tag = how if how == "docker" else "none"
    rows, warned = [], False
    for ds in a.datasets:
        for seed in a.seeds:
            t0 = time.time()
            row = {c: 0 for c in COLS}
            row.update(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), algorithm=a.algorithm, dataset=ds, status="FAILED",
                       output_path="", method_used="user algorithm", error_message="", seed=seed, sandbox=tag)
            try:
                src, final, n_orig, r, _, n_new = run_one(a, ds, seed, how)
                row.update(status="SUCCESS", n_orig=n_orig, n_new=n_new, output_path=str(final), total_mem_peak_mb=round(r.peak_mb, 1))
                if a.modality == "tabular":
                    import pandas as pd
                    row["n_augmented"] = len(pd.read_csv(final))
                    if a.record:
                        row["_metrics"] = evaluate_tabular(a, ds, seed)
                else:
                    row["_metrics"] = modality_metrics(a.modality, src, final)
            except Exception as e:  # noqa: BLE001
                row["error_message"] = f"{type(e).__name__}: {e}"[:300] if not isinstance(e, RuntimeError) else str(e)[:300]
            row["total_time_s"] = row["gen_time_s"] = round(time.time() - t0, 4)
            if row["sandbox"] == "none" and not warned:
                print("WARNING: not sandboxed - the algorithm runs on this computer as a normal process "
                      "(no Docker: only the environment variables and the limits protect it)", flush=True)
                warned = True
            print(f"{row['status']}: {a.algorithm} on {ds} (seed {seed})" + (f" - {row['error_message']}" if row["error_message"] else ""), flush=True)
            rows.append(row)
    res = Path(a.results_dir)
    res.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    import pandas as pd
    if a.modality == "tabular":
        pd.DataFrame(rows, columns=COLS).to_csv(res / f"augmentation_benchmark_{stamp}.csv", index=False)
    else:
        flat = []
        for r in rows:
            flat.append({"status": r["status"], "n_generated": 0, "time_s": r["total_time_s"], "peak_mem_mb": r["total_mem_peak_mb"],
                         "error_message": r["error_message"], "dataset": r["dataset"], "algorithm": r["algorithm"],
                         "modality": a.modality, "epochs": 0, "seed": r["seed"], "sandbox": r["sandbox"], **(r.get("_metrics") or {})})
            if r["status"] == "SUCCESS":
                flat[-1]["n_generated"] = (r.get("_metrics") or {}).get("n_gen") or r.get("n_new", 0)
        pd.DataFrame(flat).to_csv(res / f"runtime_{stamp}.csv", index=False)
    if a.record:
        print(f"recorded {record(a, rows)} runs in kb_user/user_runs.jsonl", flush=True)
    return 0


def modality_metrics(modality: str, src: Path, final: Path) -> dict:
    """The metrics the catalog runs of the modality compute in the same run (run_modality.py)."""
    try:
        import importlib
        m = importlib.import_module(f"modalities.{modality}.metrics")
        return {k: v for k, v in m.evaluate(str(src), str(final)).items() if isinstance(v, (int, float))}
    except Exception as e:  # noqa: BLE001
        return {"eval_error": f"{type(e).__name__}: {e}"[:200]}

if __name__ == "__main__":
    raise SystemExit(main())
