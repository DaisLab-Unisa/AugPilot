"""Direction and axis of every benchmark metric.

For each KB column that is a metric we declare:
  direction: 'lower' (lower is better) | 'higher' (higher is better) | 'target1' (ideal 1) | 'neutral' (not orderable)
  axis:      'fidelity' | 'diversity' | 'privacy' | 'utility'   (None for neutral metrics)

Sources:
  tabular   fd_<k>   -> evaluate_metrics.METRIC_DIRECTION; axis from FIDELITY_METRIC_KEYS / DIVERSITY_METRIC_KEYS
            priv_<k> -> bench.privacy.PRIVACY_DIRECTION (privacy axis)
            util_<k> -> evaluate_utility.UTILITY_DIRECTION; `_delta` (gain over real only) and
                        `_trs` (train on synthetic) count; `_trtr` is the reference (same for all: neutral)
  ts, graph m_<k>    -> docstring of modalities/ts/metrics.py and modalities/graph/metrics.py (reading choices
                        annotated below, where the direction is not written in the module)

The tables are static copies (importing evaluate_metrics costs ~2 s and loads sklearn): `check_against_sources()`
compares them with the original modules and is used by the tests.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

AXES = ("fidelity", "diversity", "privacy", "utility")
DIRECTIONS = ("lower", "higher", "target1", "neutral")

# ---------------------------------------------------------------- tabular
TAB_FIDELITY_KEYS = ["KL_mean", "JS_mean", "Q_multi_attr_sim", "KS_mean", "Chi2_mean", "WD_mean", "pMSE", "MAD_mean",
                     "MMD", "PCA_WD_mean", "Moment_mean_diff", "Moment_var_diff", "Moment_skew_diff", "Moment_kurt_diff"]
TAB_DIVERSITY_KEYS = ["Silhouette", "Davies-Bouldin", "Compactness_cls_k", "Precision", "Recall", "Density", "Coverage",
                      "mDCR", "FE_ratio_mean", "DBI_div", "Coverage_div"]
# copy of evaluate_metrics.METRIC_DIRECTION
TAB_FD_DIRECTION = {
    "KL_mean": "lower", "JS_mean": "lower", "Q_multi_attr_sim": "higher", "KS_mean": "lower", "Chi2_mean": "lower",
    "WD_mean": "lower", "pMSE": "lower", "MAD_mean": "lower", "MMD": "lower", "PCA_WD_mean": "lower",
    "Moment_mean_diff": "lower", "Moment_var_diff": "lower", "Moment_skew_diff": "lower", "Moment_kurt_diff": "lower",
    "Silhouette": "lower", "Davies-Bouldin": "higher", "Compactness_cls_k": "neutral", "Precision": "higher",
    "Recall": "higher", "Density": "higher", "Coverage": "higher", "mDCR": "neutral", "FE_ratio_mean": "target1",
    "DBI_div": "neutral", "Coverage_div": "higher",
}
# copy of bench.privacy.PRIVACY_DIRECTION
TAB_PRIV_DIRECTION = {
    "DCR_p5": "higher", "DCR_median": "higher", "DCR_holdout_p5": "neutral",
    "DCR_ratio": "target1", "exact_copy_rate": "lower",
    "closer_than_holdout_share": "lower", "NNDR_mean": "higher",
}
# copy of evaluate_utility.UTILITY_DIRECTION
TAB_UTIL_DIRECTION = {"f1": "higher", "bal_acc": "higher", "pr_auc": "higher"}

# ---------------------------------------------------------------- time series (modalities/ts/metrics.py)
# The module says: "All metrics are 'lower = better' except clf_acc_*".
# Reading choices: ED/DTW are nearest-neighbour distances (low = faithful) and stay on the fidelity axis
# (reading them as a copy risk is not stated in the module); DS (|acc-0.5|) is an
# indistinguishability test (fidelity); PS is the error of the predictor trained on the generated data (utility, lower is better);
# PS_trtr and clf_acc_base are references (neutral); clf_acc_aug is redundant with clf_acc_delta (neutral).
# There is no diversity or privacy metric for time series: those axes stay empty.
TS_SPEC: Dict[str, Tuple[str, Optional[str]]] = {
    "n_orig": ("neutral", None), "n_gen": ("neutral", None), "metrics_time_s": ("neutral", None),
    "MDD": ("lower", "fidelity"), "ACD": ("lower", "fidelity"), "SD": ("lower", "fidelity"),
    "KD": ("lower", "fidelity"), "ED": ("lower", "fidelity"), "DTW": ("lower", "fidelity"),
    "FD_feat": ("lower", "fidelity"), "DS": ("lower", "fidelity"),
    "PS": ("lower", "utility"), "PS_trtr": ("neutral", None),
    "clf_acc_base": ("neutral", None), "clf_acc_aug": ("neutral", None), "clf_acc_delta": ("higher", "utility"),
}

# ---------------------------------------------------------------- graphs (modalities/graph/metrics.py)
# struct_*_w1/mmd: distances between structural distributions (low = faithful). div_syn_uniqueness, div_syn_novelty,
# div_syn_pairwise_dist: higher = more varied; div_syn_feat_dup_frac (nodes): share of duplicates, low = varied.
# div_syn_feat_nn_dist and the *_orig_*/*_gen_*/*_syn_*_mean columns are descriptive or ambiguous (neutral).
# base_*/aug_*: references and absolute values (neutral); the delta_* of the GIN classifier (graph level) or
# GCN (node level) count, higher = better. imb_ratio_*: describes the composition, not the quality (neutral).
GRAPH_SPEC: Dict[str, Tuple[str, Optional[str]]] = {
    "n_syn": ("neutral", None), "gen_mode": ("neutral", None),
    "struct_deg_mmd": ("lower", "fidelity"), "struct_deg_w1": ("lower", "fidelity"),
    "struct_clust_w1": ("lower", "fidelity"), "struct_spec_mmd": ("lower", "fidelity"),
    "struct_spec_w1": ("lower", "fidelity"), "struct_spec_frac_used": ("neutral", None),
    "struct_spec_computed": ("neutral", None),
    "div_syn_uniqueness": ("higher", "diversity"), "div_syn_novelty": ("higher", "diversity"),
    "div_syn_pairwise_dist": ("higher", "diversity"), "div_orig_pairwise_dist": ("neutral", None),
    "div_syn_feat_dup_frac": ("lower", "diversity"), "div_syn_feat_nn_dist": ("neutral", None),
    "div_orig_feat_nn_dist": ("neutral", None),
    "imb_ratio_before": ("neutral", None), "imb_ratio_after": ("neutral", None),
    "delta_macro_f1": ("higher", "utility"), "delta_accuracy": ("higher", "utility"),
    "delta_auc": ("higher", "utility"),
}

NEUTRAL: Tuple[str, Optional[str]] = ("neutral", None)


def _tab_spec(col: str) -> Tuple[str, Optional[str]]:
    if col.startswith("fd_"):
        k = col[3:]
        d = TAB_FD_DIRECTION.get(k)
        if d in (None, "neutral"):
            return NEUTRAL
        return (d, "diversity" if k in TAB_DIVERSITY_KEYS else "fidelity")
    if col.startswith("priv_"):
        d = TAB_PRIV_DIRECTION.get(col[5:])
        return NEUTRAL if d in (None, "neutral") else (d, "privacy")
    if col.startswith("util_"):
        rest = col[5:]
        for suffix in ("_delta", "_trs"):
            if rest.endswith(suffix) and rest[: -len(suffix)] in TAB_UTIL_DIRECTION:
                return (TAB_UTIL_DIRECTION[rest[: -len(suffix)]], "utility")
    return NEUTRAL


def metric_spec(modality: str, column: str) -> Tuple[str, Optional[str]]:
    """(direction, axis) of a KB column; ('neutral', None) if it is not a known metric."""
    if modality == "tabular":
        return _tab_spec(column)
    if not column.startswith("m_"):
        return NEUTRAL
    k = column[2:]
    if modality == "ts":
        return TS_SPEC.get(k, NEUTRAL)
    if modality == "graph":
        return GRAPH_SPEC.get(k, NEUTRAL)
    return NEUTRAL


def is_metric_column(column: str) -> bool:
    return column.startswith(("fd_", "priv_", "util_", "m_"))


def check_against_sources() -> list:
    """Compare the static copies with the original modules; return the list of differences (empty = ok)."""
    diff = []
    import evaluate_metrics as em
    import evaluate_utility as eu
    from bench import privacy
    if dict(em.METRIC_DIRECTION) != TAB_FD_DIRECTION:
        diff.append("METRIC_DIRECTION")
    if list(em.FIDELITY_METRIC_KEYS) != TAB_FIDELITY_KEYS:
        diff.append("FIDELITY_METRIC_KEYS")
    if list(em.DIVERSITY_METRIC_KEYS) != TAB_DIVERSITY_KEYS:
        diff.append("DIVERSITY_METRIC_KEYS")
    if dict(privacy.PRIVACY_DIRECTION) != TAB_PRIV_DIRECTION:
        diff.append("PRIVACY_DIRECTION")
    if dict(eu.UTILITY_DIRECTION) != TAB_UTIL_DIRECTION:
        diff.append("UTILITY_DIRECTION")
    return diff
