#!/usr/bin/env python3
"""
main_custom.py
Full TabSyn pipeline for all CSVs in imbalanced_datasets/.

Steps per dataset:
  1. Preprocessing  – auto-detect column types, split 90/10, save .npy + .csv
  2. VAE training   – trains the tokeniser / encoder-decoder VAE
  3. Diffusion training – trains the score-based diffusion model on the latent space
  4. Sampling       – generates synthetic rows, saved as CSV

Wall-clock time and RSS memory are logged at every step.

Usage examples:
  python main_custom.py                             # all datasets
  python main_custom.py --datasets iris0 pima       # specific ones
  python main_custom.py --skip_if_exists            # resume, skip already done
  python main_custom.py --gpu 0 --steps 100
"""

import os
import sys
import json
import time
import argparse
import tracemalloc
import numpy as np
import pandas as pd
from types import SimpleNamespace

# ── optional RSS-memory monitoring (requires psutil) ──────────────────────────
try:
    import psutil as _psutil
    _PROC = _psutil.Process(os.getpid())
    def _rss_mb() -> float:
        return _PROC.memory_info().rss / 1024 ** 2
except ImportError:
    _psutil = None
    def _rss_mb() -> float:
        return float("nan")

# ── project paths ─────────────────────────────────────────────────────────────
IMBALANCED_DIR = "imbalanced_datasets"
DATA_DIR       = "data"
INFO_DIR       = "data/Info"
SYNTHETIC_DIR  = "synthetic"

# Int columns with <= this many unique values are treated as categorical.
# Float columns are always numerical. The class/target column is always last.
CAT_UNIQUE_MAX = 10


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Time / memory context manager
# ═════════════════════════════════════════════════════════════════════════════
class Step:
    """Context manager that measures elapsed time and RSS/Python memory."""

    def __init__(self, label: str):
        self.label = label
        self.elapsed_s  = 0.0
        self.rss_after  = 0.0
        self.rss_delta  = 0.0
        self.peak_py_mb = 0.0

    def __enter__(self):
        tracemalloc.start()
        self._t0 = time.perf_counter()
        self._m0 = _rss_mb()
        return self

    def __exit__(self, *_):
        self.elapsed_s  = time.perf_counter() - self._t0
        self.rss_after  = _rss_mb()
        self.rss_delta  = self.rss_after - self._m0
        _, peak         = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.peak_py_mb = peak / 1024 ** 2
        mins, secs = divmod(self.elapsed_s, 60)
        print(
            f"  [{self.label}]  "
            f"time={int(mins)}m{secs:.1f}s  "
            f"RSS={self.rss_after:.0f}MB (Δ{self.rss_delta:+.0f}MB)  "
            f"py_peak={self.peak_py_mb:.1f}MB"
        )

    def to_dict(self) -> dict:
        return {
            "elapsed_s":    round(self.elapsed_s, 2),
            "elapsed_min":  round(self.elapsed_s / 60, 2),
            "rss_mb":       round(self.rss_after, 1),
            "rss_delta_mb": round(self.rss_delta, 1),
            "py_peak_mb":   round(self.peak_py_mb, 1),
        }


# ═════════════════════════════════════════════════════════════════════════════
# 2.  Column-type auto-detection
# ═════════════════════════════════════════════════════════════════════════════
def detect_col_types(df: pd.DataFrame):
    """
    Returns (num_col_idx, cat_col_idx, target_col_idx).
    Rules:
      • float dtype                          → numerical
      • int dtype with > CAT_UNIQUE_MAX vals → numerical
      • int dtype with <= CAT_UNIQUE_MAX     → categorical
      • object / string dtype                → categorical
      • last column ('class' / target)       → always target
    """
    cols = list(df.columns)
    target_col_idx = [len(cols) - 1]
    num_col_idx, cat_col_idx = [], []

    for i, col in enumerate(cols[:-1]):
        s = df[col]
        if s.dtype.kind == "f":
            num_col_idx.append(i)
        elif s.dtype.kind in ("i", "u") and s.nunique() > CAT_UNIQUE_MAX:
            num_col_idx.append(i)
        else:
            cat_col_idx.append(i)

    return num_col_idx, cat_col_idx, target_col_idx


# ═════════════════════════════════════════════════════════════════════════════
# 3.  Index-mapping helpers  (mirrors process_dataset.py logic)
# ═════════════════════════════════════════════════════════════════════════════
def _build_idx_mappings(column_names, num_col_idx, cat_col_idx, target_col_idx):
    idx_mapping = {}
    curr_num = 0
    curr_cat = len(num_col_idx)
    curr_tgt = curr_cat + len(cat_col_idx)

    for idx in range(len(column_names)):
        if idx in set(num_col_idx):
            idx_mapping[int(idx)] = curr_num; curr_num += 1
        elif idx in set(cat_col_idx):
            idx_mapping[int(idx)] = curr_cat; curr_cat += 1
        else:
            idx_mapping[int(idx)] = curr_tgt; curr_tgt += 1

    inverse_idx_mapping = {int(v): k for k, v in idx_mapping.items()}
    idx_name_mapping    = {int(i): column_names[i] for i in range(len(column_names))}
    return idx_mapping, inverse_idx_mapping, idx_name_mapping


def _train_test_split(df, cat_columns, n_train, n_test):
    """90/10 shuffle-split; retries until every category appears in train."""
    idx  = np.arange(df.shape[0])
    seed = 1234
    max_tries = 500
    for _ in range(max_tries):
        np.random.seed(seed)
        np.random.shuffle(idx)
        tr = df.iloc[idx[:n_train]]
        te = df.iloc[idx[-n_test:]]
        if not cat_columns or all(
            len(set(tr[c])) == len(set(df[c])) for c in cat_columns
        ):
            return tr.reset_index(drop=True), te.reset_index(drop=True), seed
        seed += 1
    # fallback: just use last split even if not all categories covered
    return tr.reset_index(drop=True), te.reset_index(drop=True), seed


# ═════════════════════════════════════════════════════════════════════════════
# 4.  Dataset preparation  (CSV → data/{name}/ structure)
# ═════════════════════════════════════════════════════════════════════════════
def prepare_dataset(name: str, src_csv: str) -> None:
    """
    Reads source CSV, auto-detects column types, splits train/test,
    saves .npy arrays and .csv splits into data/{name}/, and writes
    data/{name}/info.json + data/Info/{name}.json.
    """
    df   = pd.read_csv(src_csv)
    cols = list(df.columns)
    num_col_idx, cat_col_idx, target_col_idx = detect_col_types(df)

    num_columns    = [cols[i] for i in num_col_idx]
    cat_columns    = [cols[i] for i in cat_col_idx]
    target_columns = [cols[i] for i in target_col_idx]

    print(
        f"  Columns: {len(num_columns)} numerical, "
        f"{len(cat_columns)} categorical, target={target_columns}"
    )

    save_dir = os.path.join(DATA_DIR, name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(INFO_DIR, exist_ok=True)

    dest_csv = os.path.join(save_dir, f"{name}.csv")
    df.to_csv(dest_csv, index=False)

    idx_mapping, inverse_idx_mapping, idx_name_mapping = _build_idx_mappings(
        cols, num_col_idx, cat_col_idx, target_col_idx
    )

    # 90 / 10 split  (min caps training at n-1 so there is always ≥1 test row)
    n       = df.shape[0]
    n_train = min(int(n * 0.9), n - 1)
    n_test  = n - n_train
    train_df, test_df, _ = _train_test_split(df, cat_columns, n_train, n_test)
    print(f"  Split: train={len(train_df)}, test={len(test_df)}")

    # replace '?' with NaN / 'nan'
    # cast categorical columns to object first so assigning a string to an
    # int64 column does not trigger a FutureWarning in newer pandas versions.
    for col in num_columns:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        test_df[col]  = pd.to_numeric(test_df[col],  errors="coerce")
    for col in cat_columns:
        train_df[col] = train_df[col].astype(object).replace("?", "nan")
        test_df[col]  = test_df[col].astype(object).replace("?", "nan")

    # ── numpy arrays ──────────────────────────────────────────────────────────
    def _to_num(frame, colnames):
        if colnames:
            return frame[colnames].to_numpy().astype(np.float32)
        return np.zeros((len(frame), 0), dtype=np.float32)

    def _to_cat(frame, colnames):
        # Always produce the file so utils_train.preprocess finds it and
        # concatenates the target (y) into the categorical block.
        if colnames:
            return frame[colnames].to_numpy()
        return np.zeros((len(frame), 0), dtype=object)

    X_num_tr = _to_num(train_df, num_columns)
    X_cat_tr = _to_cat(train_df, cat_columns)
    y_tr     = train_df[target_columns].to_numpy()

    X_num_te = _to_num(test_df, num_columns)
    X_cat_te = _to_cat(test_df, cat_columns)
    y_te     = test_df[target_columns].to_numpy()

    np.save(f"{save_dir}/X_num_train.npy", X_num_tr)
    np.save(f"{save_dir}/X_cat_train.npy", X_cat_tr)
    np.save(f"{save_dir}/y_train.npy",     y_tr)
    np.save(f"{save_dir}/X_num_test.npy",  X_num_te)
    np.save(f"{save_dir}/X_cat_test.npy",  X_cat_te)
    np.save(f"{save_dir}/y_test.npy",      y_te)

    # ── CSV splits ────────────────────────────────────────────────────────────
    train_save = train_df.copy()
    test_save  = test_df.copy()
    if num_columns:
        train_save[num_columns] = train_save[num_columns].astype(np.float32)
        test_save[num_columns]  = test_save[num_columns].astype(np.float32)
    train_save.to_csv(f"{save_dir}/train.csv", index=False)
    test_save.to_csv( f"{save_dir}/test.csv",  index=False)

    synth_dir = os.path.join(SYNTHETIC_DIR, name)
    os.makedirs(synth_dir, exist_ok=True)
    train_save.to_csv(f"{synth_dir}/real.csv", index=False)
    test_save.to_csv( f"{synth_dir}/test.csv", index=False)

    # ── column metadata ───────────────────────────────────────────────────────
    col_info: dict = {}
    for i in num_col_idx:
        col_info[str(i)] = {
            "type": "numerical",
            "max":  float(train_df[cols[i]].max()),
            "min":  float(train_df[cols[i]].min()),
        }
    for i in cat_col_idx + target_col_idx:
        col_info[str(i)] = {
            "type":       "categorical",
            "categories": sorted(set(train_df[cols[i]].astype(str))),
        }

    metadata: dict = {"columns": {}}
    for i in num_col_idx:
        metadata["columns"][i] = {"sdtype": "numerical", "computer_representation": "Float"}
    for i in cat_col_idx + target_col_idx:
        metadata["columns"][i] = {"sdtype": "categorical"}

    info = {
        "name":                name,
        "task_type":           "binclass",
        "header":              "infer",
        "column_names":        cols,
        "num_col_idx":         num_col_idx,
        "cat_col_idx":         cat_col_idx,
        "target_col_idx":      target_col_idx,
        "file_type":           "csv",
        "data_path":           dest_csv,
        "test_path":           None,
        "train_num":           len(train_df),
        "test_num":            len(test_df),
        "idx_mapping":         idx_mapping,
        "inverse_idx_mapping": inverse_idx_mapping,
        "idx_name_mapping":    idx_name_mapping,
        "column_info":         col_info,
        "metadata":            metadata,
    }

    with open(f"{save_dir}/info.json", "w") as fh:
        json.dump(info, fh, indent=4)
    with open(f"{INFO_DIR}/{name}.json", "w") as fh:
        json.dump(info, fh, indent=4)


# ═════════════════════════════════════════════════════════════════════════════
# 5.  Build args namespace for train / sample function calls
# ═════════════════════════════════════════════════════════════════════════════
def _make_args(name: str, device: str, cli) -> SimpleNamespace:
    """Returns a SimpleNamespace with all attributes expected by every method."""
    return SimpleNamespace(
        dataname=name,
        device=device,
        gpu=cli.gpu,
        mode="train",
        method="tabsyn",
        # TabSyn VAE
        max_beta=1e-2,
        min_beta=1e-5,
        lambd=0.7,
        # diffusion / sampling
        steps=cli.steps,
        save_path=None,
        # CTGAN
        epochs=1000,
        header=True,
        metadata=None,
        discrete=None,
        num_samples=cli.num_samples,
        generator_lr=2e-4,
        discriminator_lr=2e-4,
        generator_decay=1e-6,
        discriminator_decay=0,
        embedding_dim=1024,
        generator_dim="1024,2048,2048,1024",
        discriminator_dim="1024,2048,2048,1024",
        batch_size=500,
        save=None,
        load=None,
        sample_condition_column=None,
        sample_condition_column_value=None,
        # GReaT
        bs=16,
        # CoDi
        logdir="./codi_exp",
        train=False,
        eval=False,
        encoder_dim=None,
        encoder_dim_con="512,1024,1024,512",
        encoder_dim_dis="512,1024,1024,512",
        nf=None, nf_con=16, nf_dis=64,
        input_size=None, cond_size=None, output_size=None,
        activation="relu",
        training_batch_size=4096,
        eval_batch_size=2100,
        T=50,
        beta_1=1e-5, beta_T=0.02,
        lr_con=2e-3, lr_dis=2e-3,
        total_epochs_both=20000,
        grad_clip=1.0, parallel=False,
        sample_step=2000,
        mean_type="epsilon", var_type="fixedsmall",
        ns_method=0, lambda_con=0.2, lambda_dis=0.2,
        # TabDDPM
        ddim=False,
        # SMOTE
        cat_encoding="one-hot",
    )


# ═════════════════════════════════════════════════════════════════════════════
# 6.  Safe module import helper
# ═════════════════════════════════════════════════════════════════════════════
def _load_fn(module_name: str, fn_name: str = "main"):
    """
    Import a function from a dotted module path.
    Unlike utils.execute_function, this raises a proper exception instead of
    calling exit(1), so errors are caught by the per-dataset try/except.
    """
    import importlib
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Cannot import '{module_name}': {exc}\n"
            f"Make sure the 'tabsyn' conda environment is active and all "
            f"requirements are installed (pip install -r requirements.txt)."
        ) from exc
    try:
        return getattr(mod, fn_name)
    except AttributeError as exc:
        raise ImportError(f"Function '{fn_name}' not found in '{module_name}'.") from exc


# ═════════════════════════════════════════════════════════════════════════════
# 7.  Main entry point
# ═════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Run TabSyn on CSVs in imbalanced_datasets/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--datasets", nargs="*", default=None,
        help="Dataset names without .csv (default: all in imbalanced_datasets/)",
    )
    parser.add_argument("--gpu",  type=int, default=0,
                        help="GPU index (default: 0; -1 to force CPU)")
    parser.add_argument("--steps", type=int, default=50,
                        help="NFE steps for diffusion sampling (default: 50)")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Synthetic rows to generate (default: same as training set)")
    parser.add_argument("--skip_if_exists", action="store_true",
                        help="Skip datasets that already have a synthetic CSV")
    cli = parser.parse_args()

    import torch
    if cli.gpu >= 0 and torch.cuda.is_available():
        device = f"cuda:{cli.gpu}"
    else:
        device = "cpu"
    print(f"Device: {device}")

    # Import the three TabSyn functions once, before the dataset loop.
    # _load_fn raises ImportError with a clear message if anything is missing.
    vae_train_fn  = _load_fn("tabsyn.vae.main")
    diff_train_fn = _load_fn("tabsyn.main")
    sample_fn     = _load_fn("tabsyn.sample")

    if cli.datasets:
        names = cli.datasets
    else:
        names = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(IMBALANCED_DIR)
            if f.endswith(".csv") and not f.startswith(".")
        )

    print(f"Datasets to process ({len(names)}): {names}\n")

    all_results: list = []
    global_t0 = time.perf_counter()

    for name in names:
        src_csv = os.path.join(IMBALANCED_DIR, f"{name}.csv")
        out_csv = os.path.join(SYNTHETIC_DIR, name, "tabsyn.csv")

        if not os.path.exists(src_csv):
            print(f"WARNING: {src_csv} not found – skipping.")
            continue

        if cli.skip_if_exists and os.path.exists(out_csv):
            print(f"Skipping {name}  (synthetic CSV already exists at {out_csv})")
            continue

        print(f"\n{'='*62}")
        print(f"  Dataset: {name}")
        print(f"{'='*62}")
        result: dict = {"dataset": name, "error": None}
        dataset_t0 = time.perf_counter()

        try:
            # ── Step 1: preprocessing ─────────────────────────────────────────
            print("Step 1/4 — Preprocessing")
            with Step("preprocessing") as st:
                prepare_dataset(name, src_csv)
            result["preprocessing"] = st.to_dict()

            args = _make_args(name, device, cli)

            # ── Step 2: train VAE ─────────────────────────────────────────────
            print("Step 2/4 — Training VAE")
            with Step("vae_train") as st:
                vae_train_fn(args)
            result["vae_train"] = st.to_dict()

            # ── Step 3: train diffusion ───────────────────────────────────────
            print("Step 3/4 — Training diffusion model")
            with Step("diffusion_train") as st:
                diff_train_fn(args)
            result["diffusion_train"] = st.to_dict()

            # ── Step 4: generate synthetic CSV ────────────────────────────────
            print("Step 4/4 — Generating synthetic data")
            args.save_path = out_csv
            with Step("sample") as st:
                sample_fn(args)
            result["sample"]     = st.to_dict()
            result["output_csv"] = out_csv
            print(f"  Synthetic CSV → {out_csv}")

        except Exception as exc:
            import traceback
            result["error"] = str(exc)
            print(f"\nERROR processing {name}:\n{traceback.format_exc()}")

        dataset_elapsed = time.perf_counter() - dataset_t0
        result["total_dataset_elapsed_s"] = round(dataset_elapsed, 2)
        dm, ds = divmod(dataset_elapsed, 60)
        print(f"  ── {name} total: {int(dm)}m{ds:.1f}s ──")
        all_results.append(result)

    total_elapsed = time.perf_counter() - global_t0
    tm, ts = divmod(total_elapsed, 60)
    print(f"\n{'='*62}")
    print(f"ALL DONE.  Total elapsed: {int(tm)}m{ts:.1f}s")

    ok  = sum(1 for r in all_results if r["error"] is None)
    err = len(all_results) - ok
    print(f"Successful: {ok} / {len(all_results)}   Errors: {err}")

    summary_path = "results_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"Summary → {summary_path}")


if __name__ == "__main__":
    main()
