"""Tools of the agent: schemas for the Anthropic API + safe execution.

Every tool returns a JSON-serializable dict; errors are dicts {"error": ...} (never silent).
Expensive runs go through a confirmation on the UI side: the model can NOT confirm by itself, because
`execute_pending` is called only by the HTTP route /api/assistant/confirm.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
import secrets
import sys
import time
import zipfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import catalog, config, datasets_tools, evidence, install_check, recommender
from .kb.metrics_spec import metric_spec

MOD = {"type": "string", "enum": list(config.MODALITIES), "description": "tabular | ts (time series) | graph (graphs)"}


def _t(name, desc, props, required):
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "properties": props, "required": required}}


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    _t("list_algorithms", "List the catalog algorithms of a modality with status (executable/wired/described), "
       "strategy and tags. Only 'executable' and 'wired' ones can be launched. Returns the counts by status and up to 60 "
       "names plus counts by GPU need, task type and (graphs) level; filter with status=executable|wired|described, "
       "contains=<text>, needs_gpu=true|false|unknown, task=<text, e.g. view>, level=node|graph instead of asking for everything.",
       {"modality": MOD, "status": {"type": "string", "enum": ["executable", "wired", "described"]},
        "contains": {"type": "string"}, "limit": {"type": "integer", "description": "default 60, max 300"},
        "needs_gpu": {"type": "string", "enum": ["true", "false", "unknown"]}, "task": {"type": "string"},
        "level": {"type": "string"}}, ["modality"]),
    _t("describe_algorithm", "Algorithm card: paper, source, status, notes and a summary of the measured results.",
       {"modality": MOD, "algorithm": {"type": "string"}}, ["modality", "algorithm"]),
    _t("list_datasets", "List the datasets on disk for a modality (to propose to the user).",
       {"modality": MOD}, ["modality"]),
    _t("analyze_dataset", "Statistics of an available dataset (rows/columns, classes, imbalance, missing values; ts: "
       "length/channels; graphs: nodes/edges/classes). Takes the name, not arbitrary paths.",
       {"modality": MOD, "dataset": {"type": "string"}, "label_col": {"type": "string", "description": "tabular only, optional"}},
       ["modality", "dataset"]),
    _t("register_dataset", "Adds a dataset UPLOADED BY THE USER to the knowledge base so that recommendations can use it. It proposes a "
       "description and the meta-features (rows, columns, imbalance...) and returns status=needs_confirmation: show them to the user, "
       "who can correct them (call again with description or meta_features) and confirms with the button in the UI. Nothing is saved before. "
       "Benchmark datasets are already in the knowledge base.",
       {"modality": MOD, "dataset": {"type": "string"}, "label_col": {"type": "string", "description": "tabular only, optional"},
        "description": {"type": "string", "description": "what the dataset is and what its rows represent, as corrected by the user"},
        "meta_features": {"type": "object", "description": "numeric corrections, e.g. {\"ir\": 4.2}"}},
       ["modality", "dataset"]),
    _t("register_algorithm", "Adds an algorithm SUPPLIED BY THE USER (a folder or .zip) to the catalog. It reads README, license and "
       "requirements WITHOUT running any code, finds the catalog algorithms most similar to it and the datasets where they were measured "
       "(an estimate), and returns status=needs_confirmation: show the card to the user, who can correct it (call again with description, "
       "license, name) and confirms with the button in the UI. Nothing is saved before. The algorithm stays 'described' (it cannot be "
       "launched) unless the folder has augment.py with def augment(...): tabular def augment(df, label_col, n_new, seed) -> DataFrame of new rows; "
       "time series def augment(X, y, n_new, seed) -> (X_new, y_new); graphs def augment(data, n_new, seed) -> data with the new nodes or graphs. "
       "The modality is also deduced from the code (field modality_deduced): if it differs from the one given, tell the user. The card lists "
       "code_flags (calls such as subprocess, socket, eval found in the code: a warning to show, not proof of anything) and the archive hash. "
       "Runs always need the user's confirmation; if the algorithm has requirements, prepare_algorithm_env must run first.",
       {"modality": MOD, "path": {"type": "string", "description": "folder or .zip given by the user"}, "key": {"type": "string", "description": "short id, letters, digits, - or _"},
        "name": {"type": "string"}, "description": {"type": "string"}, "license": {"type": "string"}},
       ["modality", "path", "key"]),
    _t("prepare_algorithm_env", "Creates the dedicated Python environment of an algorithm SUPPLIED BY THE USER (kb_user/envs/<key>) and installs "
       "its requirements.txt from PyPI with binary wheels only (no setup.py is executed); with Docker it also builds the image the runs use "
       "without network. It installs packages, so it always returns status=needs_confirmation: show the packages to the user and wait.",
       {"algorithm": {"type": "string"}, "modality": MOD}, ["algorithm", "modality"]),
    _t("evaluate_user_algorithm", "Measures an algorithm SUPPLIED BY THE USER on benchmark datasets (default: its suggested datasets, at most 5) "
       "with seeds 0, 1 and 2, evaluates the outputs and adds the runs to the knowledge base (kb_user/user_runs.jsonl), so that it can be "
       "ranked by recommend_algorithms. It runs the user's code, so it always returns status=needs_confirmation.",
       {"algorithm": {"type": "string"}, "modality": MOD, "datasets": {"type": "array", "items": {"type": "string"}}},
       ["algorithm", "modality"]),
    _t("recommend_algorithms", "Deterministic recommender: ranks the algorithms with rationale, source of the numbers and status. "
       "Algorithms without measurements are NOT ranked (field unranked).",
       {"modality": MOD, "task": {"type": "string", "description": "ts/graph: generation | view | oversampling"},
        "dataset": {"type": "string"}, "n_rows": {"type": "integer"}, "n_cols": {"type": "integer"},
        "imbalance_ratio": {"type": "number"}, "gpu": {"type": "boolean", "description": "false = GPU not available"},
        "time_budget_s": {"type": "number"}, "need_privacy": {"type": "boolean"}, "need_fairness": {"type": "boolean"},
        "need_constraints": {"type": "boolean"},
        "priority": {"type": "string", "enum": list(recommender.PRIORITIES),
                     "description": "priority profile: balanced | utility | fidelity | diversity | privacy | speed"},
        "executable_only": {"type": "boolean"}, "top_k": {"type": "integer"}}, ["modality"]),
    _t("explain_recommendation", "Explains the recommend_algorithms advice using only numbers computed from the benchmark KB: "
       "score breakdown (weight x axis score, sum = score), strongest and weakest metrics, comparison "
       "with the second and third, similar datasets used as evidence, warnings. If the KB is missing it returns an error: "
       "do not explain in words an advice that has no evidence.",
       {"modality": MOD, "dataset": {"type": "string"},
        "priority": {"type": "string", "enum": list(recommender.PRIORITIES)},
        "algorithm": {"type": "string", "description": "optional: defaults to the top-ranked one"},
        "task": {"type": "string"}, "gpu": {"type": "boolean"}, "time_budget_s": {"type": "number"},
        "need_privacy": {"type": "boolean"}, "need_fairness": {"type": "boolean"}, "need_constraints": {"type": "boolean"},
        "executable_only": {"type": "boolean"}}, ["modality", "dataset"]),
    _t("run_augmentation", "Launches generation ASYNCHRONOUSLY and returns a task_id. With more than one algorithm, "
       "more than one dataset or more than 5 epochs it does NOT start: it requires the user's explicit confirmation in the UI "
       "(it returns status=needs_confirmation; tell the user and wait). Rejects 'described' algorithms. Tabular runs "
       "write to dedicated folders (augmented_ui/, runtime_results_ui/; ts/graph: augmented_ui_<m>/, "
       "runtime_results_ui_<m>/) without resuming previous runs and without touching the benchmark results. Datasets "
       "uploaded by the user (list_datasets: user=true) can be run, but not together with benchmark ones.",
       {"modality": MOD, "algorithms": {"type": "array", "items": {"type": "string"}},
        "datasets": {"type": "array", "items": {"type": "string"}}, "epochs": {"type": "integer", "description": "default 5"},
        "n_samples": {"type": "integer"}, "device": {"type": "string", "enum": ["cpu", "cuda"]}},
       ["modality", "algorithms", "datasets"]),
    _t("get_task_status", "Status of a launched task (RUNNING/SUCCESS/FAILED...) and the last log lines. With wait_s (1-60) "
       "the call waits up to that many seconds for the task to finish before answering: use it right after run_augmentation "
       "(up to 3 times) instead of answering 'it is running'.",
       {"task_id": {"type": "string"}, "wait_s": {"type": "integer", "description": "optional, 0-60"}}, ["task_id"]),
    _t("evaluate", "Evaluates (asynchronously) the already generated outputs with the modality's metrics; they must exist.",
       {"modality": MOD, "dataset": {"type": "string"}, "algorithms": {"type": "array", "items": {"type": "string"}}},
       ["modality", "dataset", "algorithms"]),
    _t("compare_results", "Comparison table from the measured CSVs (each row lists its sources). The only way to get numbers to cite.",
       {"modality": MOD, "dataset": {"type": "string"}, "algorithms": {"type": "array", "items": {"type": "string"}},
        "metrics": {"type": "array", "items": {"type": "string"}}}, ["modality"]),
    _t("explain_metrics", "Verified explanation: for (dataset, algorithm) reads the real values from the CSVs, with the definition and direction of "
       "each metric and its position among the measured algorithms. If you pass claimed_values it compares them with the real data.",
       {"modality": MOD, "dataset": {"type": "string"}, "algorithm": {"type": "string"},
        "metrics": {"type": "array", "items": {"type": "string"}},
        "claimed_values": {"type": "object", "description": "{metric: value} to verify"}},
       ["modality", "dataset", "algorithm"]),
]

GLOSSARY = {  # from evaluate_metrics.py; direction only where certain
    "KL_mean": ("Mean Kullback-Leibler divergence per attribute", "lower"),
    "JS_mean": ("Mean Jensen-Shannon divergence per attribute", "lower"),
    "Q_multi_attr_sim": ("Cosine-based multi-attribute similarity", None),
    "KS_mean": ("Mean Kolmogorov-Smirnov statistic", "lower"),
    "Chi2_mean": ("Mean chi-square test (categorical attributes)", None),
    "WD_mean": ("Mean Wasserstein distance", "lower"),
    "pMSE": ("Propensity MSE: how well a discriminator can tell real from synthetic", "lower"),
    "MAD_mean": ("Normalized mean absolute difference", None),
    "MMD": ("Maximum Mean Discrepancy (multiscale RBF kernel)", "lower"),
    "PCA_WD_mean": ("Wasserstein on the first PCA components", None),
    "Moment_mean_diff": ("Difference of the means", None), "Moment_var_diff": ("Difference of the variances", None),
    "Moment_skew_diff": ("Difference of the skewness", None), "Moment_kurt_diff": ("Difference of the kurtosis", None),
    "Silhouette": ("Separability of the synthetic clusters relative to the real ones", None),
    "Davies-Bouldin": ("Dispersion and separation index", None),
    "Compactness_cls_k": ("Intra-class compactness", None),
    "Precision": ("k-NN Precision: share of synthetic samples inside the real support", "higher"),
    "Recall": ("k-NN Recall: share of the real support covered by the synthetic samples", "higher"),
    "Density": ("Density k-NN", None),
    "Coverage": ("k-NN Coverage: share of real samples with a synthetic neighbour", "higher"),
    "mDCR": ("Mean distance from the nearest real record", None),
    "FE_ratio_mean": ("Mean Feature Entropy ratio", None),
    "DBI_div": ("Davies-Bouldin on the generated data", None),
    "Coverage_div": ("Fraction of real quantiles covered by the synthetic samples", None),
}
DIR_TXT = {"lower": "lower is better", "higher": "higher is better", None: "direction not verified in the project"}


@dataclass
class ToolContext:
    task_manager: Any = None
    pending: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    session_id: str = ""
    launched: Dict[str, str] = field(default_factory=dict)      # plan signature -> task id of the run launched from this session


# ---------------------------------------------------------------- read-only tools
def _list_algorithms(ctx, a):
    """Compact list: the 210 algorithms with all their fields filled the model's context. By default only
    status and name; filters `status`, `contains` and `limit` (default 60) to go into detail."""
    c = catalog.get_catalog(a["modality"])
    cnt: Dict[str, int] = {}
    for x in c["algorithms"]:
        cnt[x["status"]] = cnt.get(x["status"], 0) + 1
    xs = c["algorithms"]
    if a.get("status"):
        xs = [x for x in xs if x["status"] == a["status"]]
    if a.get("contains"):
        q = str(a["contains"]).lower()
        xs = [x for x in xs if q in x["key"].lower() or q in str(x.get("name", "")).lower()
              or any(q in str(t).lower() for t in (x.get("tags") or []))]
    def _gpu(x):
        v = x.get("needs_gpu")
        return "unknown" if v is None or str(v) == "None" else ("true" if str(v).lower() == "true" else "false")
    if a.get("needs_gpu"):
        xs = [x for x in xs if _gpu(x) == str(a["needs_gpu"]).lower()]
    if a.get("task"):
        xs = [x for x in xs if str(a["task"]).lower() in str(x.get("task", "")).lower()]
    if a.get("level"):
        xs = [x for x in xs if str(a["level"]).lower() == str(x.get("level", "")).lower()]
    lim = max(1, min(int(a.get("limit") or 60), 300))
    algos = [{k: x[k] for k in ("key", "status", "strategy", "needs_gpu", "task", "level") if k in x and str(x[k]) != "None"}
             for x in xs[:lim]]
    out = {"modality": a["modality"], "counts_by_status": cnt, "n_total": len(c["algorithms"]), "n_matching": len(xs)}
    for field, name in (("gpu", "counts_by_needs_gpu"), ("task", "counts_by_task"), ("level", "counts_by_level")):
        cc: Dict[str, int] = {}
        for x in xs:
            v = _gpu(x) if field == "gpu" else str(x.get(field) or "")
            if v and v != "None":
                cc[v] = cc.get(v, 0) + 1
        if cc:
            out[name] = cc            # counts on the filtered result, BEFORE the list: a truncated result does not lose them
    if len(xs) > lim:
        out["truncated"] = (f"showing {lim} of {len(xs)}: the other {len(xs) - lim} are NOT shown; narrow with status=, contains=, "
                            "needs_gpu=, task=, level=, or raise limit. Never name algorithms that are not in the list")
    out["algorithms"] = algos
    out["warnings"] = c["warnings"][:5]
    out["source"] = ("config.CORE_ALGORITHMS + assistant/kb/benchmark.csv (status) + Algorithms/Algorithms.md (paper)"
                     if a["modality"] == "tabular" else "modalities.list_specs()")
    return out


def _describe(ctx, a):
    x = catalog.find(a["modality"], a["algorithm"])
    out = dict(x)
    if a["modality"] == "tabular":
        t = evidence.tabular_runtime(); m = evidence.tabular_metrics()
        r = t[(t["algo"] == x["key"])] if not t.empty else t
        out["measured_runs"] = {"success": int((r["status"] == "SUCCESS").sum()) if len(r) else 0,
                                "failed": int((r["status"] != "SUCCESS").sum()) if len(r) else 0,
                                "datasets": sorted(set(r["ds"])) if len(r) else [],
                                "source": sorted(set(r["source"]))[:5] if len(r) else []}
        out["measured_quality_datasets"] = sorted(set(m.loc[m["algo"] == x["key"], "ds"])) if not m.empty else []
    else:
        r = evidence.modality_runtime(a["modality"])
        r = r[r["algo"] == x["key"]] if not r.empty and "algo" in r else r
        out["measured_runs"] = {"n": int(len(r)), "source": sorted(set(r["source"]))[:5] if len(r) else []}
    if not out["measured_runs"].get("success", out["measured_runs"].get("n", 0)):
        out["evidence_note"] = "no measured result: I do not know how it behaves here"
    return out


def _list_datasets(ctx, a):
    return datasets_tools.list_datasets(a["modality"])


def _analyze(ctx, a):
    lab = a.get("label_col") or a.get("label") or a.get("target")
    try:
        return datasets_tools.analyze_dataset(a["modality"], a["dataset"], lab)
    except ValueError as e:
        if lab and "does not exist" in str(e):     # column invented by the model: fall back to the automatic detection
            r = datasets_tools.analyze_dataset(a["modality"], a["dataset"], None)
            r["note"] = f"column {lab!r} does not exist; the label was detected automatically (see label_column_basis)"
            return r
        raise


_RECOMMEND_ARGS = set(inspect.signature(recommender.recommend).parameters) - {"modality", "kb_dir", "detail"}


_META_NUM = ("n_rows", "n_cols", "ir", "low_card_frac", "n_min", "n_series", "length_T", "dims_D", "has_labels", "n_classes",
             "n_graphs", "n_nodes", "avg_nodes", "avg_edges", "n_features")


def _auto_description(mod, r, feats):
    if mod == "tabular":
        cc = r.get("class_counts") or {}
        parts = [f"Tabular dataset with {r.get('rows')} rows and {r.get('columns')} columns"]
        if cc:
            parts.append(f"{len(cc)} classes, imbalance ratio {r.get('imbalance_ratio')}")
        return ", ".join(parts) + "."
    return f"{mod} dataset: " + ", ".join(f"{k}={v:g}" for k, v in feats.items()) + "."


def _register_dataset(ctx, a):
    mod, name = a["modality"], a["dataset"]
    r = datasets_tools.analyze_dataset(mod, name, a.get("label_col") or None)
    if not r.get("user"):
        return {"error": f"{name!r} is a benchmark dataset: it is already in the knowledge base. register_dataset is only for datasets uploaded by the user"}
    feats = recommender.meta_from_analysis(mod, r)
    for k, v in (a.get("meta_features") or {}).items():
        if k not in _META_NUM:
            return {"error": f"unknown meta-feature {k!r}; allowed: {', '.join(_META_NUM)}"}
        try:
            feats[k] = float(v)
        except (TypeError, ValueError):
            return {"error": f"meta-feature {k!r} must be a number, got {v!r}"}
    card = {"dataset": name, "modality": mod, "level": "", "meta_features": feats, "label_column": r.get("label_column"),
            "description": (a.get("description") or "").strip() or _auto_description(mod, r, feats)}
    pid = secrets.token_hex(4)
    ctx.pending[pid] = {"kind": "register_dataset", "args": card, "created": time.time(), "why": "the user must confirm the dataset description"}
    return {"status": "needs_confirmation", "pending_id": pid, "reason": "the user must confirm the dataset description and meta-features",
            "message": "Nothing has been saved. Show the user the description and the meta-features and ask whether they are right. "
                       "If they correct something, call register_dataset again with description or meta_features. "
                       "They confirm with the button in the UI; wait for their message.", "plan": card}


def _register_algorithm(ctx, a):
    from .kb import algo_intake
    mod, key = a["modality"], str(a["key"]).strip().lower()
    try:
        info = algo_intake.analyze(str(a["path"]))
    except (ValueError, OSError, zipfile.BadZipFile) as e:
        return {"error": f"cannot read the algorithm: {e}"}
    desc = (a.get("description") or "").strip() or info["description"]
    sim = algo_intake.similar_algorithms(mod, desc + " " + str(a.get("name") or key))
    card = {"key": key, "modality": mod, "modality_deduced": info["modality"] or "unknown", "name": (a.get("name") or key).strip(),
            "description": desc, "license": (a.get("license") or info["license"]).strip(), "requirements": info["requirements"],
            "python_files": info["python_files"], "similar_algorithms": sim, "source_path": str(a["path"]),
            "suggested_datasets": algo_intake.suggested_datasets(mod, [s["algorithm"] for s in sim]),
            "status": "executable" if info["runnable"] else "described", "archive_sha256": info["archive_sha256"],
            "code_flags": info["code_flags"],
            "run_command": (f"run_user_algorithm.py --modality {mod} --algorithm {key}" if info["runnable"] else "")}
    pid = secrets.token_hex(4)
    ctx.pending[pid] = {"kind": "register_algorithm", "args": card, "created": time.time(), "why": "the user must confirm the algorithm card"}
    return {"status": "needs_confirmation", "pending_id": pid, "reason": "the user must confirm the algorithm card", "plan": card,
            "message": ("WARNING: the modality deduced from the code is " + info["modality"] + ", not " + mod + ". " if info["modality"] and info["modality"] != mod else "")
                       + ("Code to look at before running it: " + "; ".join(info["code_flags"]) + ". " if info["code_flags"] else "")
                       + "Nothing has been saved and no code was run. Show the user the description, license, requirements, similar algorithms and "
                       "suggested datasets (an estimate from the similar algorithms, not a measurement) and ask whether they are right. "
                       "They confirm with the button in the UI; wait for their message."}


def _user_algo(mod: str, key: str) -> Dict[str, Any]:
    key = str(key).lower().strip()
    c = next((x for x in catalog.get_catalog(mod)["algorithms"] if x["key"] == key), None)
    if c is None or c.get("source") != "user":
        raise ValueError(f"{key!r} is not an algorithm supplied by the user for {mod}: register it first with register_algorithm")
    if c["status"] != "executable" or not c.get("dir"):
        raise ValueError(f"{key}: only described (no augment.py with def augment): it cannot be run")
    return c


def _prepare_env(ctx, a):
    from .kb import sandbox, user_env
    c = _user_algo(a["modality"], a["algorithm"])
    base = tabular_python() if a["modality"] == "tabular" else modality_python(a["modality"])
    docker = sandbox.docker_available()
    cmd = [sys.executable, "-m", "assistant.kb.user_env", "--key", c["key"], "--algo-dir", c["dir"], "--base-python", base]
    plan = {"algorithm": c["key"], "packages": c.get("requirements") or [], "binary_wheels_only": True,
            "environment": f"kb_user/envs/{c['key']}", "docker_image": f"augpilot-user-{c['key']}" if docker else "none (Docker not available)"}
    pid = secrets.token_hex(4)
    why = "it installs Python packages from PyPI (binary wheels only) into a new environment for this algorithm"
    ctx.pending[pid] = {"kind": "prepare_env", "args": plan, "cmd": cmd, "created": time.time(), "why": why}
    return {"status": "needs_confirmation", "pending_id": pid, "reason": why, "plan": plan,
            "message": "Nothing has been installed. Show the user the packages and ask them to confirm with the button in the UI; "
                       "after the confirmation follow the task with get_task_status, then launch the run."}


def _evaluate_user(ctx, a):
    c = _user_algo(a["modality"], a["algorithm"])
    dss = a.get("datasets") or (c.get("suggested_datasets") or [])
    if not dss:
        from .kb import user_store
        card = next((x for x in user_store.load_algorithms() if x.get("key") == c["key"]), {})
        dss = card.get("suggested_datasets") or []
    if not dss:
        raise ValueError("no suggested datasets for this algorithm: pass datasets explicitly (benchmark datasets of list_datasets)")
    v = _validate_run({"modality": a["modality"], "algorithms": [c["key"]], "datasets": list(dss)[:5]})
    v["seeds"] = [0, 1, 2]
    pid = secrets.token_hex(4)
    why = needs_confirmation(v) + f"; {len(v['datasets'])} datasets x 3 seeds, results added to the knowledge base"
    ctx.pending[pid] = {"kind": "evaluate_user", "args": v, "created": time.time(), "why": why}
    return {"status": "needs_confirmation", "pending_id": pid, "reason": why,
            "plan": {k: x for k, x in v.items() if k != "user_algo_dirs"},
            "message": "Nothing has been launched. The user must confirm with the button in the UI; wait for their message."}


def _recommend(ctx, a):
    # the model sometimes adds parameters of other tools (e.g. `contains`) or puts null: they are discarded instead of failing
    kw = {k: v for k, v in a.items() if k in _RECOMMEND_ARGS and v is not None}
    return recommender.recommend(a["modality"], **kw)


# ---------------------------------------------------------------- execution
GX_SYNTHCITY = {"gx-nflow", "gx-adsgan", "gx-bayesnet", "gx-privbayes"}   # they run in envs/gen_extra (synthcity)


def _catalog_key(k, cat) -> str:
    """The catalog key for a name the model wrote: the key itself, or the only key whose normalized form (or display
    name) matches, e.g. 'gx-ctabganplus' or 'CTAB-GAN+' -> 'ctabgan-plus'. Otherwise the name is returned unchanged."""
    k = str(k).lower().strip()
    if k in cat:
        return k
    def norm(s):
        s = str(s or "").lower().replace("+", "plus")
        return re.sub(r"[^a-z0-9]", "", s[3:] if s.startswith("gx-") else s)
    n = norm(k)
    hits = {key for key, x in cat.items() if n and n in (norm(key), norm(x.get("name")))}
    return hits.pop() if len(hits) == 1 else k


def _validate_run(a) -> Dict[str, Any]:
    mod = a["modality"]
    algos = a.get("algorithms") or []
    dss = a.get("datasets") or []
    if not algos or not dss:
        raise ValueError("at least one algorithm and one dataset are required: 'all' is not accepted, list the names "
                         "(a run takes at most 20 algorithms and 20 datasets)")
    if len(algos) > 20 or len(dss) > 20:
        raise ValueError(f"too many: a run takes at most 20 algorithms and 20 datasets (got {len(algos)} and {len(dss)}); "
                         "propose a bounded subset instead")
    if mod == "tabular" and any(str(k).lower().strip() in GX_SYNTHCITY for k in algos) and not (config.ROOT / "envs" / "gen_extra").is_dir():
        bad = sorted(str(k).lower().strip() for k in algos if str(k).lower().strip() in GX_SYNTHCITY)
        raise ValueError(f"{', '.join(bad)} need the environment envs/gen_extra, which is not installed on this machine: "
                         "choose another algorithm (list_algorithms) and say so to the user")
    cat = {x["key"]: x for x in catalog.get_catalog(mod)["algorithms"]}
    algos = [_catalog_key(k, cat) for k in algos]
    a["algorithms"] = algos
    for k in algos:
        k = str(k).lower().strip()
        if not config.NAME_RE.match(k) or k not in cat:
            raise ValueError(f"algorithm not in the catalog: {k!r}")
        if cat[k]["status"] == "described":
            raise ValueError(f"{k}: only described, not executable")
        why = "" if cat[k].get("source") == "user" else install_check.explain(mod, k)
        if why and k not in GX_SYNTHCITY:     # gx-*: dedicated message above
            raise ValueError(f"{k}: {why}. Choose another algorithm (list_algorithms) and tell the user what is missing")
    nu = sum(1 for k in algos if cat[str(k).lower().strip()].get("source") == "user")
    if nu > 1:
        raise ValueError("run one algorithm supplied by the user at a time")
    if nu:
        from .kb import user_env
        k0 = next(str(k).lower().strip() for k in algos if cat[str(k).lower().strip()].get("source") == "user")
        if cat[k0].get("requirements") and not user_env.ready(k0, cat[k0]["dir"]):
            raise ValueError(f"{k0} has requirements and its environment is not ready: call prepare_algorithm_env(algorithm='{k0}') first "
                             "(the user confirms the installation), then launch the run again")
    if nu and nu != len(algos):
        raise ValueError("do not mix algorithms supplied by the user with catalog algorithms in the same run: launch them separately")
    names, user_flags = [], []
    for d in dss:
        p = datasets_tools.resolve_dataset(mod, str(d))
        names.append(p.stem)
        user_flags.append(datasets_tools.is_user_dataset(mod, p))
    if any(user_flags) and not all(user_flags):
        raise ValueError("do not mix user-uploaded datasets and benchmark datasets in the same run: "
                         "launch them separately")
    ep = int(a.get("epochs") or 5)
    ns = a.get("n_samples")
    if ep < 1 or ep > 100000 or (ns is not None and (int(ns) < 1 or int(ns) > 10_000_000)):
        raise ValueError(f"epochs must be 1..100000 (default 5) and n_samples 1..10000000; got epochs={ep}, "
                         f"n_samples={ns}. Omit them to use the defaults.")
    dev = a.get("device") or "cpu"
    if dev not in ("cpu", "cuda"):
        raise ValueError("allowed device: cpu | cuda")
    return {"modality": mod, "algorithms": [str(k).lower().strip() for k in algos], "datasets": names,
            "epochs": ep, "n_samples": int(ns) if ns else None, "device": dev, "user_data": bool(user_flags and all(user_flags)),
            "user_algo_dirs": {k: cat[k]["dir"] for k in [str(x).lower().strip() for x in algos] if cat[k].get("source") == "user" and cat[k].get("dir")}}


def needs_confirmation(v) -> Optional[str]:
    why = []
    if len(v["algorithms"]) > config.CONFIRM_MAX_ALGOS:
        why.append(f"{len(v['algorithms'])} algorithms")
    if len(v["datasets"]) > config.CONFIRM_MAX_DATASETS:
        why.append(f"{len(v['datasets'])} datasets")
    if v["epochs"] > config.CONFIRM_MAX_EPOCHS:
        why.append(f"{v['epochs']} epochs")
    if v.get("user_algo_dirs"):
        from .kb import sandbox, user_env
        k = v["algorithms"][0]
        img = user_env.status(k).get("image")
        why.insert(0, "it runs code supplied by the user" + ("" if sandbox.mode(img) == "docker" else
                                                            " NOT sandboxed (no Docker: it runs on this computer, without the API keys and with memory and time limits)"))
    return ", ".join(why) or None


def tabular_python() -> str:
    """Interpreter of envs/tabular (ENV_PYTHONS['tabular'] of config.py); sys.executable if the environment is not there."""
    try:
        import config as root_config
        return root_config.ENV_PYTHONS.get("tabular") or sys.executable
    except Exception:  # noqa: BLE001
        return sys.executable


def modality_python(modality: str) -> str:
    """Interpreter of envs/<modality> (ts, graph), which has torch for the metrics; sys.executable if the environment is not there."""
    try:
        import config as root_config
        return root_config.get_env_python(modality)
    except Exception:  # noqa: BLE001
        return sys.executable


def ui_dirs() -> Dict[str, str]:
    r = str(config.ROOT)
    return {"augmented": f"{r}/{config.UI_AUGMENTED_DIR}", "results": f"{r}/{config.UI_RESULTS_DIR}",
            "evaluation": f"{r}/{config.UI_EVAL_DIR}"}


def ui_modality_dirs(modality: str) -> Dict[str, str]:
    """Folders dedicated to the ts/graph runs launched from the UI and the assistant (run_modality.py --out-dir/--results-dir)."""
    r = str(config.ROOT)
    return {"augmented": f"{r}/{config.UI_OUT_DIRS[modality]}", "results": f"{r}/{config.UI_RES_DIRS[modality]}"}


def _build_cmd(v) -> List[str]:
    root = str(config.ROOT)
    if v.get("user_algo_dirs"):
        from .kb import user_env
        k, mod = v["algorithms"][0], v["modality"]
        d = ui_dirs() if mod == "tabular" else ui_modality_dirs(mod)
        cmd = [tabular_python() if mod == "tabular" else modality_python(mod), f"{root}/run_user_algorithm.py", "--modality", mod,
               "--algorithm", k, "--algo-dir", v["user_algo_dirs"][k], "--datasets", *v["datasets"],
               "--augmented-dir", d["augmented"], "--results-dir", d["results"]]
        st = user_env.status(k)
        if st.get("status") == "ready":
            cmd += ["--python", st["python"]] + (["--image", st["image"]] if st.get("image") else [])
        if v.get("user_data"):
            cmd += ["--datasets-dir", str(config.user_dir(mod))]
        if v.get("seeds"):
            cmd += ["--seeds", *[str(s) for s in v["seeds"]], "--record", "--evaluation-dir", ui_dirs()["evaluation"]]
        if v["n_samples"]:
            cmd += ["--n-samples", str(v["n_samples"])]
        return cmd
    if v["modality"] == "tabular":
        d = ui_dirs()
        # dedicated folders and no resume: a relaunch neither skips work silently nor overwrites the benchmark
        cmd = [tabular_python(), f"{root}/main.py", "--algorithms", *v["algorithms"], "--datasets", *v["datasets"],
               "--epochs", str(v["epochs"]), "--augmented-dir", d["augmented"], "--results-dir", d["results"],
               "--no-resume"]
        if v.get("user_data"):      # datasets uploaded by the user: main.py looks for them in their folder
            cmd += ["--datasets-dir", str(config.user_dir("tabular"))]
        if v["n_samples"]:
            cmd += ["--n-samples", str(v["n_samples"])]
        cmd += ["--use-gpu", "--device", "cuda"] if v["device"] == "cuda" else ["--no-gpu"]
        return cmd
    md = ui_modality_dirs(v["modality"])
    cmd = [modality_python(v["modality"]), f"{root}/run_modality.py", "--modality", v["modality"], "--algorithms", *v["algorithms"],
           "--datasets", *v["datasets"], "--epochs", str(v["epochs"]), "--device", v["device"],
           "--out-dir", md["augmented"], "--results-dir", md["results"]]
    if v["n_samples"]:
        cmd += ["--n_samples", str(v["n_samples"])]
    return cmd


def _launch(ctx: ToolContext, task_type: str, cmd: List[str]) -> Dict[str, Any]:
    tm = ctx.task_manager
    if tm is None:
        return {"error": "task manager not available"}
    active = tm.get_active_task()
    if active:
        return {"error": f"a task is already running ({active.task_id}): follow it with get_task_status(task_id='{active.task_id}', wait_s=60) "
                         "until it finishes, then launch this one (or ask the user whether to stop it)"}
    task = tm.create_task(task_type, cmd, config.ROOT)
    tm.start_task(task)
    out = {"status": "started", "task_id": task.task_id,
           "next": ("call get_task_status with wait_s=60 (up to 4 times) to follow it to the end, then report the final status"
                    if task_type == "augmentation" else
                    "call get_task_status with wait_s=60 to follow the evaluation, then read the results with compare_results "
                    "or explain_metrics")}
    um = cmd[cmd.index("--modality") + 1] if "--modality" in cmd and "--algo-dir" in cmd else "tabular"   # user algorithm on ts/graph
    if um != "tabular":
        out["output_dirs"] = {"augmented": config.UI_OUT_DIRS[um], "results": config.UI_RES_DIRS[um]}
    elif "--augmented-dir" in cmd or "--augmented_dir" in cmd:
        out["output_dirs"] = {"augmented": config.UI_AUGMENTED_DIR, "results": config.UI_RESULTS_DIR,
                              "evaluation": config.UI_EVAL_DIR}
    elif "--out-dir" in cmd:
        m = cmd[cmd.index("--modality") + 1]
        out["output_dirs"] = {"augmented": config.UI_OUT_DIRS[m], "results": config.UI_RES_DIRS[m]}
    return out


def _run(ctx, a):
    v = _validate_run(a)
    why = needs_confirmation(v)
    if why:
        pid = secrets.token_hex(4)
        ctx.pending[pid] = {"kind": "run", "args": v, "created": time.time(), "why": why}
        return {"status": "needs_confirmation", "pending_id": pid, "reason": why,
                "message": "Nothing has been launched. The user must confirm with the button in the UI; "
                           "ask them to do so and wait for their message.", "plan": {k: x for k, x in v.items() if k != "user_algo_dirs"}}
    sig = json.dumps(v, sort_keys=True, default=str)
    tm = ctx.task_manager
    prev = ctx.launched.get(sig)
    old = tm.get_task(prev) if prev and tm is not None and hasattr(tm, "get_task") else None
    if old is not None and getattr(old, "status", None) in ("FAILED", "STOPPED"):      # the same run is never relaunched on its own
        pid = secrets.token_hex(4)
        reason = f"this exact run already ended as {old.status} (task {prev})"
        ctx.pending[pid] = {"kind": "run", "args": v, "created": time.time(), "why": reason}
        return {"status": "needs_confirmation", "pending_id": pid, "reason": reason,
                "message": "Nothing has been launched. Explain the cause of the previous failure to the user (get_task_status shows it) "
                           "and relaunch only if they confirm with the button in the UI.", "plan": v}
    out = _launch(ctx, "augmentation", _build_cmd(v))
    if out.get("status") == "started":
        ctx.launched[sig] = out["task_id"]
    return out


def execute_pending(ctx: ToolContext, pending_id: str, approve: bool) -> Dict[str, Any]:
    """Called ONLY by the confirmation route (human action)."""
    p = ctx.pending.pop(pending_id, None)
    if p is None:
        return {"error": "unknown or expired confirmation"}
    if time.time() - p["created"] > 3600:
        return {"error": "confirmation expired (> 1 hour)"}
    if not approve:
        return {"status": "rejected", "message": "the user declined: nothing was launched or saved", "plan": p["args"]}
    if p["kind"] == "register_algorithm":
        from .kb import user_store
        from .kb import algo_intake
        card = dict(p["args"])
        if card["status"] == "executable":
            card["dir"] = str(algo_intake.install(card.pop("source_path"), card["key"], user_store.user_kb_dir() / "algorithms"))
        else:
            card.pop("source_path", None)
        saved = user_store.add_algorithm(card)
        msg = ("It can be launched with run_augmentation; the user confirms every run because it executes their code. " if card["status"] == "executable"
               else "It is listed as 'described': it cannot be launched (no augment.py with def augment). ")
        return {"status": "registered", "algorithm": saved["key"],
                "message": msg + "Its suggested datasets are an estimate from similar algorithms and are replaced by measured scores once it is run."}
    if p["kind"] == "register_dataset":
        from .kb import user_store
        c = p["args"]
        row = dict(c["meta_features"], modality=c["modality"], dataset=c["dataset"], level=c.get("level", ""), description=c["description"])
        saved = user_store.add_dataset(row)
        return {"status": "registered", "dataset": saved["dataset"],
                "message": "The dataset is now in the knowledge base with the confirmed description: recommend_algorithms uses its meta-features "
                           "to find the most similar benchmark datasets. Its runs are added to the knowledge base only when the user runs algorithms on it."}
    task_type = {"run": "augmentation", "evaluate_user": "augmentation", "prepare_env": "environment"}.get(p["kind"], "evaluation")
    return _launch(ctx, task_type, p["cmd"] if "cmd" in p else _build_cmd(p["args"]))


_ABS_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:Users|home|mnt|root)/)[^\s'\"]*")


def _scrub(text: str) -> str:
    """Remove absolute paths (and so user names and machines) from a log text."""
    return _ABS_RE.sub(lambda m: m.group(0).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or "<path>", text)


def _known_tasks(tm) -> List[Dict[str, Any]]:
    out = []
    for k, t in list(getattr(tm, "tasks", {}).items())[-6:]:
        try:
            out.append({"task_id": str(k), "status": str(t.to_dict().get("status", ""))})
        except Exception:  # noqa: BLE001
            out.append({"task_id": str(k)})
    return out


def _resolve_task(ctx, raw: str):
    """Find the task even if the model copied the id badly (missing or swapped digits, placeholder, '...').
    Return (task, id, note) or (None, id, error message)."""
    tm = ctx.task_manager
    tid = raw.strip().rstrip(".…").strip()
    if config.NAME_RE.match(tid):
        t = tm.get_task(tid)
        if t:
            return t, tid, None
    ids = [str(k) for k in list(getattr(tm, "tasks", {}))]
    if tid in ctx.pending:
        return None, tid, (f"{tid} is a pending_id (a plan waiting for the user's confirmation), not a task_id: nothing has been "
                           "launched yet. Ask the user to press Confirm; after that the launch returns the task_id")
    import difflib
    hexrun = re.match(r"[0-9a-f]+", re.sub(r"^[^0-9a-zA-Z]+", "", tid).lower())
    h = hexrun.group(0) if hexrun else ""
    near: List[str] = []
    if len(h) >= 3:
        near = [k for k in ids if k.startswith(h)]                                  # start of the id
        if len(near) != 1:
            near = difflib.get_close_matches(h, ids, n=2, cutoff=0.7)               # missing or swapped digits
            if len(near) == 2 and (difflib.SequenceMatcher(None, h, near[0]).ratio()
                                   - difflib.SequenceMatcher(None, h, near[1]).ratio()) < 0.15:
                near = []
        if len(near) != 1:
            lead = [k for k in ids if k[:3] == h[:3]]
            near = lead if len(lead) == 1 else []
    if len(near) == 1:
        return tm.get_task(near[0]), near[0], f"task_id '{tid}' not found: assumed {near[0]} (the closest known task); copy the id exactly next time"
    return None, tid, f"unknown task {tid!r}: use the task_id returned by run_augmentation or evaluate (the known tasks are listed in known_tasks)"


def _status(ctx, a):
    if ctx.task_manager is None:
        return {"error": "task manager not available"}
    t, tid, info = _resolve_task(ctx, str(a["task_id"]))
    if not t:
        return {"error": info, "known_tasks": _known_tasks(ctx.task_manager)}
    note = info
    wait = max(0, min(int(a.get("wait_s") or 0), 60))
    t_end = time.time() + wait
    while wait and time.time() < t_end and str(t.to_dict().get("status", "")).upper() in ("PENDING", "QUEUED", "RUNNING", "STARTED"):
        time.sleep(0.5)
    d = t.to_dict()
    d.pop("command", None)               # the command line contains absolute paths of the machine
    with t._lock:
        d["log_tail"] = [_scrub(l.rstrip()) for l in t.logs[-15:]]
    if d.get("error"):
        d["error"] = _scrub(str(d["error"]))
    st = str(d.get("status", "")).upper()
    d["finished"] = st not in ("PENDING", "QUEUED", "RUNNING", "STARTED")
    d["note"] = ("still running: tell the user and stop polling" if not d["finished"]
                 else "finished: report the outcome (status, duration) and, if it succeeded, offer evaluate")
    if note:
        d["note"] = note + ". " + d["note"]
    if d["finished"]:
        try:                              # runs on the user's own datasets enter the knowledge base overlay
            from .kb import user_runs
            user_runs.collect("tabular")
        except Exception:  # noqa: BLE001  never breaks the status answer
            pass
    if d["finished"] and st == "SUCCESS":
        # the process exits with 0 even when an (algorithm, dataset) pair failed: the logs are read
        with t._lock:
            fails = [_scrub(l.rstrip()) for l in t.logs if "FAILED" in l and " on " in l]
        if fails:
            d["failed_pairs"] = [f[:300] for f in fails[:10]]
            d["status"] = "COMPLETED_WITH_FAILURES"
            d["note"] = ("finished but at least one algorithm/dataset pair FAILED (see failed_pairs): no output was produced for it. "
                         "Say so plainly with the error, do not claim a file was written, do not call evaluate for it")
    return d


def _evaluate(ctx, a):
    mod = a["modality"]
    p = datasets_tools.resolve_dataset(mod, a["dataset"])
    algos = [str(x).lower().strip() for x in a["algorithms"]]
    if not algos or any(not config.NAME_RE.match(x) for x in algos):
        raise ValueError("invalid algorithms")
    missing = []
    for k in algos:
        out = (config.ROOT / config.UI_AUGMENTED_DIR / k / f"{p.stem}_augmented.csv" if mod == "tabular"
               else config.ROOT / config.UI_OUT_DIRS[mod] / f"{p.stem}__{k}{'.npz' if mod == 'ts' else '.pt'}")
        if not out.is_file():
            missing.append(str(out.relative_to(config.ROOT)).replace("\\", "/"))
    if missing:
        return {"error": "no generated output to evaluate for these algorithm/dataset pairs: run run_augmentation first, wait for get_task_status to report SUCCESS, then call evaluate",
                "missing": missing}
    if mod == "tabular":
        d = ui_dirs()
        cmd = [tabular_python(), f"{config.ROOT}/evaluate_metrics.py", "--dataset", p.stem, "--algorithms", *algos,
               "--augmented_dir", d["augmented"], "--output_dir", d["evaluation"]]
        if datasets_tools.is_user_dataset(mod, p):
            cmd += ["--datasets_dir", str(config.user_dir("tabular"))]
    else:
        if not (config.ROOT / "modalities" / mod / "metrics.py").is_file():
            return {"error": f"modalities/{mod}/metrics.py does not exist yet: metrics not available"}
        rest = algos[1:]                     # ts/graph: one algorithm at a time; the first is evaluated and what remains is reported
        algos = algos[:1]
        from modalities.base import env_python, get_spec
        ext = ".npz" if mod == "ts" else ".pt"
        gen = f"{config.ROOT}/{config.UI_OUT_DIRS[mod]}/{p.stem}__{algos[0]}{ext}"
        code = ("import json,sys,importlib;m=importlib.import_module('modalities.'+sys.argv[1]+'.metrics');"
                "print(json.dumps(m.evaluate(sys.argv[2],sys.argv[3]),default=float))")
        cmd = [env_python(get_spec(mod, algos[0]).env), "-c", code, mod, str(p), gen]
    out = _launch(ctx, "evaluation", cmd)
    if mod != "tabular" and rest and isinstance(out, dict) and out.get("status") == "started":
        out["remaining_algorithms"] = rest
        out["note_algorithms"] = (f"for ts/graph one algorithm is evaluated at a time: '{algos[0]}' has been started; when it finishes "
                                  f"call evaluate again for the others, one per call: {', '.join(rest)}")
    return out


# ---------------------------------------------------------------- results
def _kb_compare(mod, ds, algs, want):
    from .kb import store
    kb = store.load_kb()
    if kb is None:
        return {"rows": [], "message": "no local result and no benchmark KB: I do not know"}
    d = kb.rows(mod)
    if ds:
        d = d[d["_ds"] == ds]
    if algs:
        d = d[d["_algo"].isin({store.canon_algo(x) for x in algs})]
    rows = []
    for (dd, aa), _g in d[d["status"].isin(store.COMPLETED_STATUSES)].groupby(["_ds", "_algo"]):
        r = _kb_pair(mod, dd, aa, want)
        if r:
            rows.append({"dataset": dd, "algorithm": aa, "n_runs": r["n_runs"], "source": KB_SOURCE,
                         **{k: v["value"] for k, v in r["values"].items()}})
    out = {"modality": mod, "n_rows": len(rows), "rows": rows[:40], "source": KB_SOURCE,
           "note": "median over the completed runs in the benchmark KB"}
    if len(rows) > 40:
        out["truncated"] = f"showing 40 rows out of {len(rows)}: filter by dataset or algorithms"
    if not rows:
        out["message"] = "no result for these filters in the KB: I do not know"
        if ds:
            allds = kb.rows(mod)
            ok = allds[(allds["_ds"] == ds) & allds["status"].isin(store.COMPLETED_STATUSES)]
            names = sorted(set(ok["_algo"]))
            if names:
                out["measured_on_this_dataset"] = names[:40]
                lv = sorted({str(x) for x in ok["level"] if str(x) and str(x) != "nan"})
                out["hint"] = ("the requested algorithms were not measured on this dataset; pick from "
                               "measured_on_this_dataset" + (f" (this dataset is at level: {', '.join(lv)})" if lv else ""))
    return out


FIDELITY_COLS = ["N_Generated", "KL_mean", "JS_mean", "Q_multi_attr_sim", "KS_mean", "Chi2_mean", "WD_mean", "pMSE", "MAD_mean",
                 "MMD", "PCA_WD_mean", "Moment_mean_diff", "Moment_var_diff", "Moment_skew_diff", "Moment_kurt_diff"]
DIVERSITY_COLS = ["Silhouette", "Davies-Bouldin", "Compactness_cls_k", "Precision", "Recall", "Density", "Coverage", "mDCR",
                  "FE_ratio_mean", "DBI_div", "Coverage_div"]


def _metric_filter(want):
    """The model sometimes passes group names ("fidelity", "diversity", "all") instead of columns: they are expanded, and a filter
    that recognizes nothing must not empty the result."""
    if not want:
        return None
    if isinstance(want, str):
        want = [want]
    out = []
    for w in want:
        k = str(w).strip().lower()
        if k in ("fidelity", "fidelity metrics"):
            out += FIDELITY_COLS
        elif k in ("diversity", "diversity metrics"):
            out += DIVERSITY_COLS
        elif k in ("all", "*", "any", "everything"):
            return None
        else:
            out.append(str(w))
    return out


def _compare(ctx, a):
    mod = a["modality"]
    ds = evidence.canon_ds(a["dataset"]) if a.get("dataset") else None
    algs = {evidence.canon_algo(x) for x in a.get("algorithms") or []} or None
    want = _metric_filter(a.get("metrics"))
    rows: List[Dict[str, Any]] = []
    if mod == "tabular":
        m = evidence.tabular_metrics(); t = evidence.tabular_runtime()
        if m.empty:
            return _kb_compare(mod, ds, algs, want)
        if ds:
            m = m[m["ds"] == ds]
        if algs:
            m = m[m["algo"].isin(algs)]
        for _, r in m.iterrows():
            row = {"dataset": r["ds"], "algorithm": r["algo"], "sources": r["sources"]}
            for c in m.columns:
                if c in ("ds", "algo", "sources"):
                    continue
                if want and c not in want:
                    continue
                v = evidence.fnum(r[c])
                if v is not None:
                    row[c] = v
            tt = t[(t["ds"] == r["ds"]) & (t["algo"] == r["algo"]) & (t["status"] == "SUCCESS")] if not t.empty else t
            if len(tt) and (not want or "total_time_s" in want):
                row["total_time_s_median"] = evidence.fnum(tt["total_time_s"].median())
                row["time_source"] = sorted(set(tt["source"]))[0]
            rows.append(row)
    else:
        d = evidence.modality_runtime(mod)
        if d.empty:
            return _kb_compare(mod, ds, algs, want)
        if ds and "ds" in d:
            d = d[d["ds"] == ds]
        if algs and "algo" in d:
            d = d[d["algo"].isin(algs)]
        for _, r in d.iterrows():
            row = {k: (evidence.fnum(v) if not isinstance(v, str) else v) for k, v in r.items()
                   if k not in ("algo", "ds", "error_message") and (not want or k in want or k in ("algorithm", "dataset", "status", "source"))}
            rows.append({k: v for k, v in row.items() if v is not None})
    if not rows:      # no local result for these filters: the benchmark KB is consulted (source declared)
        kbr = _kb_compare(mod, ds, algs, want)
        if kbr.get("rows") or kbr.get("measured_on_this_dataset"):
            return kbr
    out = {"modality": mod, "n_rows": len(rows), "rows": rows[:80]}
    if len(rows) > 80:
        out["truncated"] = f"showing 80 rows out of {len(rows)}"
    if not rows:
        out["message"] = "no result for these filters: I do not know"
    return out


def _metrics_doc(mod) -> Optional[str]:
    f = config.ROOT / "modalities" / mod / "metrics.py"
    try:
        return ast.get_docstring(ast.parse(f.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001
        return None


KB_SOURCE = "assistant/kb/benchmark.csv"


def _kb_pair(mod: str, ds: str, alg: str, want=None):
    """Median per metric over all the completed runs of (dataset, algorithm) in the benchmark KB.
    Used when the local CSVs (evaluation_metrics/, runtime_results_<m>/) do not have the pair: the KB is the source
    of the paper's measurements for the three modalities. None if the pair is not there."""
    from .kb import store
    kb = store.load_kb()
    if kb is None:
        return None
    d = kb.rows(mod)
    d = d[(d["_ds"] == store.canon(ds)) & (d["_algo"] == store.canon_algo(alg)) & d["status"].isin(store.COMPLETED_STATUSES)]
    if d.empty:
        return None
    vals = {}
    for c in d.columns:
        if not (c.startswith("fd_") or c.startswith("m_")) or c in ("m_gen_mode",):
            continue
        name = c[3:] if c.startswith("fd_") else c[2:]
        if want and name not in want and c not in want:
            continue
        v = d[c].dropna()
        if len(v) and str(v.dtype) != "object":
            vals[name] = {"value": evidence.fnum(v.median()), "n_runs": int(len(v))}
    if "time_s" in d:
        t = d["time_s"].dropna()
        if len(t):
            vals["time_s"] = {"value": evidence.fnum(t.median()), "n_runs": int(len(t))}
    return {"n_runs": int(len(d)), "seeds": sorted({int(x) for x in d["seed"].dropna()}) if "seed" in d else [],
            "values": vals}


def _kb_explain(mod, ds, alg, want, claimed):
    r = _kb_pair(mod, ds, alg, want)
    if r is None:
        from .kb import store
        kb = store.load_kb()
        avail = []
        if kb is not None:
            d = kb.rows(mod)
            avail = sorted(set(d.loc[d["_ds"] == store.canon(ds), "_algo"]))[:40]
        return {"error": f"no measured result for {alg} on {ds} ({mod}) in the local CSVs or in the benchmark KB: "
                         "say it is not measured", "algorithms_measured_on_this_dataset": avail}
    out_m, mism = {}, []
    for k, e in r["values"].items():
        desc, direction = GLOSSARY.get(k, ("metric defined in the modality's metrics code; definition not in the glossary", None))
        item = {"value": e["value"], "n_runs": e["n_runs"], "definition": desc, "direction": DIR_TXT[direction],
                "source": KB_SOURCE}
        if k in claimed:
            try:
                ok = abs(float(claimed[k]) - e["value"]) <= max(1e-3, 0.005 * abs(e["value"]))
            except (TypeError, ValueError):
                ok = False
            item["claimed_value_matches"] = ok
            if not ok:
                mism.append(k)
        out_m[k] = item
    res = {"modality": mod, "dataset": ds, "algorithm": alg, "metrics": out_m, "n_runs": r["n_runs"], "seeds": r["seeds"],
           "source": KB_SOURCE, "note": "values are the median over the completed runs in the benchmark KB"}
    unk = [c for c in claimed if c not in out_m]
    if mism:
        res["MISMATCH"] = f"claimed values do NOT match the data: {mism}"
    if unk:
        res["unverifiable_claims"] = unk
    return res


def _explain(ctx, a):
    mod = a["modality"]
    ds = evidence.canon_ds(a["dataset"]); alg = evidence.canon_algo(a["algorithm"])
    want = _metric_filter(a.get("metrics"))
    claimed = a.get("claimed_values") or {}
    if mod != "tabular":
        d = evidence.modality_runtime(mod)
        r = d[(d.get("ds") == ds) & (d.get("algo") == alg)] if not d.empty and "ds" in d else d
        if d.empty or not len(r):
            return _kb_explain(mod, ds, alg, want, claimed)
        row = r.iloc[-1]
        return {"modality": mod, "dataset": ds, "algorithm": alg, "source": row["source"],
                "values": {k: (evidence.fnum(v) if not isinstance(v, str) else v) for k, v in row.items()
                           if k not in ("algo", "ds", "error_message", "source")},
                "metrics_doc": _metrics_doc(mod) or "modalities/%s/metrics.py not available: unknown definitions" % mod}
    m = evidence.tabular_metrics()
    if m.empty:
        return _kb_explain(mod, ds, alg, want, claimed)
    same = m[m["ds"] == ds]
    r = same[same["algo"] == alg]
    if not len(r):
        return _kb_explain(mod, ds, alg, want, claimed)
    row = r.iloc[0]
    out_m, mism = {}, []
    for c in m.columns:
        if c in ("ds", "algo", "sources") or (want and c not in want):
            continue
        v = evidence.fnum(row[c])
        if v is None:
            continue
        desc, direction = GLOSSARY.get(c, ("metric not documented in evaluate_metrics.py", None))
        e = {"value": v, "definition": desc, "direction": DIR_TXT[direction],
             "source": "evaluation_metrics/diversity_all_datasets.csv" if c in evidence.DIVERSITY_HIGHER_BETTER + [
                 "Silhouette", "Davies-Bouldin", "Compactness_cls_k", "Density", "mDCR", "FE_ratio_mean", "DBI_div", "Coverage_div"]
             else "evaluation_metrics/fidelity_all_datasets.csv"}
        col = same[c].dropna()
        if len(col) > 1 and direction:
            pos = int((col < v).sum() + 1) if direction == "lower" else int((col > v).sum() + 1)
            e["position"] = f"rank {pos} of {len(col)} algorithms measured on {ds}"
        out_m[c] = e
        if c in claimed:
            try:
                ok = abs(float(claimed[c]) - v) <= max(1e-3, 0.005 * abs(v))
            except (TypeError, ValueError):
                ok = False
            e["claimed_value_matches"] = ok
            if not ok:
                mism.append(c)
    unk = [c for c in claimed if c not in out_m]
    res = {"modality": mod, "dataset": ds, "algorithm": alg, "metrics": out_m,
           "note": "kamino-* and variants are averaged" if alg == "kamino" else ""}
    if mism:
        res["MISMATCH"] = f"claimed values do NOT match the data: {mism}"
    if unk:
        res["unverifiable_claims"] = unk
    return res


def _explain_reco(ctx, a):
    mod = a["modality"]
    kw = {k: a[k] for k in ("task", "gpu", "time_budget_s", "need_privacy", "need_fairness", "need_constraints",
                            "executable_only") if k in a}
    r = recommender.recommend(mod, dataset=a["dataset"], priority=a.get("priority") or "balanced", top_k=1000,
                              detail=True, **kw)
    if r.get("evidence") != "kb":
        return {"error": "no evidence from the benchmark KB for this modality: there is no advice to explain "
                         "(see `method`)", "modality": mod, "method": r.get("method")}
    ranking = r["ranking"]
    if not ranking:
        return {"error": "no ranked candidate for these filters", "unranked": r["unranked"][:20],
                "excluded": r["excluded"][:20]}
    if a.get("algorithm"):
        key = evidence.canon_algo(a["algorithm"])
        t = next((x for x in ranking if x["algorithm"] == key), None)
        if t is None:
            return {"error": f"{key} is not among the ranked algorithms", "ranked": [x["algorithm"] for x in ranking]}
    else:
        t = ranking[0]
    ms = []
    for c, sc in (t.get("metric_scores") or {}).items():
        d, ax = metric_spec(mod, c)
        e = {"metric": c, "axis": ax, "direction": d, "score": sc}
        if (t.get("metric_values") or {}).get(c) is not None:
            e["value"] = t["metric_values"][c]
        ms.append(e)
    ms.sort(key=lambda e: (-(e["score"] if e["score"] is not None else -1), e["metric"]))
    others = [x for x in ranking if x is not t and x["rank"] <= 3][:2]
    if t["rank"] > 3:
        others = ranking[:2]
    comp = []
    for o in others:
        dc = {ax: round(t["contributions"].get(ax, 0.0) - o["contributions"].get(ax, 0.0), 2) for ax in r["weights"]}
        comp.append({"algorithm": o["algorithm"], "name": o.get("name") or o["algorithm"], "rank": o["rank"], "score": o["score"],
                     "score_diff": round(t["score"] - o["score"], 2), "contribution_diff_by_axis": dc,
                     "axis_most_favourable": max(dc, key=dc.get) if dc else None,
                     "axis_least_favourable": min(dc, key=dc.get) if dc else None,
                     "other_axis_scores": o["axis_scores"], "other_warnings": o["warnings"]})
    return {"modality": mod, "dataset": a["dataset"], "scope": r["scope"], "profile": r["profile"], "method": r["method"],
            "algorithm": t["algorithm"], "name": t.get("name") or t["algorithm"], "rank": t["rank"], "n_ranked": r["n_ranked_total"], "score": t["score"],
            "weights": r["weights"], "weights_declared": r["weights_declared"], "axes_available": r["axes_available"],
            "axis_scores": t["axis_scores"], "contributions": t["contributions"],
            "contributions_sum": round(sum(t["contributions"].values()), 2),
            "n_metrics": len(ms), "strongest_metrics": ms[:5], "weakest_metrics": ms[::-1][:5],
            "comparison": comp, "similar_datasets": r["similar_datasets"], "evidence": t["evidence"],
            "n_runs": t["n_runs"], "n_seeds": t["n_seeds"], "failure_rate": t["failure_rate"], "warnings": t["warnings"],
            "source": r["kb"]["file"],
            "note": "all numbers are computed from the KB; the causes (why it is better) are not in the data: hypotheses to be labelled as such"}


HANDLERS: Dict[str, Callable] = {
    "list_algorithms": _list_algorithms, "describe_algorithm": _describe, "list_datasets": _list_datasets,
    "analyze_dataset": _analyze, "recommend_algorithms": _recommend, "run_augmentation": _run,
    "register_dataset": _register_dataset, "register_algorithm": _register_algorithm, "get_task_status": _status, "evaluate": _evaluate, "compare_results": _compare, "explain_metrics": _explain,
    "explain_recommendation": _explain_reco, "prepare_algorithm_env": _prepare_env, "evaluate_user_algorithm": _evaluate_user,
}


_MOD_ALIASES = {"tab": "tabular", "table": "tabular", "tabular": "tabular", "tabulardata": "tabular",
                "timeseries": "ts", "time_series": "ts", "time-series": "ts", "series": "ts", "ts": "ts",
                "graphs": "graph", "graph": "graph", "network": "graph"}


def _algo_name(x):
    """Accetta 'smote', {'key': 'smote'}, {'name': ...}, {'algorithm': ...}."""
    if isinstance(x, dict):
        for k in ("key", "algorithm", "name", "id"):
            if isinstance(x.get(k), str):
                return x[k]
    return x


def normalize_args(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Tolerate the forms models actually use: modality synonyms, a string in place of a list,
    algorithms passed as dictionaries, numbers as strings. It invents nothing: unrecognized values are kept."""
    a = dict(args)
    if isinstance(a.get("modality"), str):
        m = a["modality"].strip().lower()
        a["modality"] = _MOD_ALIASES.get(m, m)
    for k in ("algorithms", "datasets"):
        v = a.get(k)
        if isinstance(v, (str, dict)):
            v = [v]
        if isinstance(v, list):
            a[k] = [_algo_name(x) for x in v]
    for k in ("algorithm", "dataset"):
        if isinstance(a.get(k), (dict, list)):
            v = a[k][0] if isinstance(a[k], list) and a[k] else a[k]
            a[k] = _algo_name(v)
    if name == "run_augmentation":
        for k in ("epochs", "n_samples"):
            if isinstance(a.get(k), str) and a[k].strip().isdigit():
                a[k] = int(a[k])
            if a.get(k) in (0, ""):
                a.pop(k)                 # 0 or empty = "not given": the defaults apply
        if isinstance(a.get("device"), str):
            d = a["device"].strip().lower()
            a["device"] = "cuda" if d in ("gpu", "cuda", "cuda:0") else ("cpu" if d in ("cpu", "") else d)
    return a


def _infer_modality(args: Dict[str, Any]) -> str:
    """Modality omitted by the model: the one where the named dataset exists; if it cannot be told, tabular (the main one)."""
    names = [args.get("dataset")] + list(args.get("datasets") or [])
    for n in names:
        if not n:
            continue
        for mod in config.MODALITIES:
            try:
                datasets_tools.resolve_dataset(mod, str(n))
                return mod
            except Exception:  # noqa: BLE001
                continue
    algs = [str(x).lower().strip() for x in ([args.get("algorithm")] + list(args.get("algorithms") or [])) if x]
    for mod in config.MODALITIES:                        # without a dataset: the modality where the named algorithms exist
        keys = {a["key"] for a in catalog.get_catalog(mod)["algorithms"]}
        if algs and all(x in keys for x in algs):
            return mod
    return "tabular"


def dispatch(ctx: ToolContext, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    h = HANDLERS.get(name)
    if h is None:
        return {"error": f"unknown tool: {name}; the available tools are: {', '.join(sorted(HANDLERS))}"}
    if not isinstance(args, dict):
        return {"error": "invalid arguments"}
    args = normalize_args(name, args)
    if not args.get("modality") and name in HANDLERS and "modality" in TOOL_SCHEMAS[[x["name"] for x in TOOL_SCHEMAS].index(name)]["input_schema"]["properties"]:
        args["modality"] = _infer_modality(args)
    req = TOOL_SCHEMAS[[x["name"] for x in TOOL_SCHEMAS].index(name)]["input_schema"].get("required", [])
    miss = [k for k in req if args.get(k) in (None, "", [])]
    if miss:
        return {"error": f"missing required argument(s): {', '.join(miss)}; call the tool again with them"}
    try:
        if "modality" in TOOL_SCHEMAS[[s["name"] for s in TOOL_SCHEMAS].index(name)]["input_schema"]["properties"]:
            if args.get("modality") not in config.MODALITIES:
                return {"error": f"modality must be one of {list(config.MODALITIES)} (got {args.get('modality')!r})"}
        return h(ctx, args)
    except (ValueError, KeyError, FileNotFoundError, PermissionError) as e:
        return {"error": f"{type(e).__name__}: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"internal error in tool {name}: {type(e).__name__}: {e}"}
