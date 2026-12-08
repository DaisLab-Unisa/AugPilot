"""Benchmark coverage (WP8b): how many expected combinations are in the KB and with which outcome.

    python -m bench.coverage_table [--kb-dir assistant/kb] [--out bench/COVERAGE.md]

Expected per modality (and level for graphs) = datasets of the subset (D15/WP6) x algorithms measured in that
modality x seeds 0,1,2, using the algorithms compatible with the level (node-level and graph-level graphs have
different methods: the expected set per level is derived from the algorithms present in the KB for that level).
Outcomes: SUCCESS, FALLBACK (declared reimplementation), FAILED, MISSING (expected combination without a row).
The known exceptions (time limits, datasets without labels) are in ECCEZIONI and are reported separately.
SUCCESS rows with fewer samples than requested (synth_shortfall > 0, tabular only) are listed at the end.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = [0, 1, 2]
DATASETS = {
    "tabular": ["iris0", "ecoli1", "yeast1", "yeast3", "pima", "abalone9-18", "cleveland-0_vs_4", "new-thyroid1",
                "vowel0", "page-blocks-1-3_vs_4", "Migraine_onevsrest_3", "Obesity_onevsrest_0"],
    "ts": ["sine_small", "sine_cls", "cbf", "stock", "energy", "tv_air"],
}
# exceptions decided and to be declared in the paper: (modality, algorithm, dataset) -> reason
ECCEZIONI = {
    ("ts", "sigcwgan", "energy"): "over the 2-hour limit per combination (s0 FAILED by timeout; s1, s2 not run)",
    ("tabular", "prefair", "vowel0"): "over the 2-hour limit per combination (stopped on the 3 seeds, no rows)",
}
# class-conditioned models: not applicable to TS datasets without labels (catalog_info/datasets_ts.json)
for _ds in ("energy", "stock", "tv_air"):
    for _alg in ("tsgm-cgan", "tsgm-cbetavae"):
        ECCEZIONI[("ts", _alg, _ds)] = "not applicable: dataset without labels"


def load_bench(kb_dir: Path) -> pd.DataFrame:
    pq, csv = kb_dir / "benchmark.parquet", kb_dir / "benchmark.csv"
    if pq.is_file():
        return pd.read_parquet(pq)
    return pd.read_csv(csv)


def expected(b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mod in ("tabular", "ts"):
        algos = sorted(b.loc[b.modality == mod, "algorithm"].unique())
        rows += [(mod, "", d, a, s) for d in DATASETS[mod] for a in algos for s in SEEDS]
    g = b[b.modality == "graph"]
    for lvl in sorted(g["level"].fillna("").unique()):
        gl = g[g.level.fillna("") == lvl]
        rows += [("graph", lvl, d, a, s) for d in sorted(gl.dataset.unique())
                 for a in sorted(gl.algorithm.unique()) for s in SEEDS]
    return pd.DataFrame(rows, columns=["modality", "level", "dataset", "algorithm", "seed"])


def build(kb_dir: Path) -> str:
    b = load_bench(kb_dir)
    b["level"] = b["level"].fillna("") if "level" in b else ""
    exp = expected(b)
    key = ["modality", "level", "dataset", "algorithm", "seed"]
    m = exp.merge(b[key + ["status", "eval_status"] + [c for c in ("synth_shortfall",) if c in b]], on=key, how="left")
    m["esito"] = m["status"].fillna("MISSING")
    extra = b.merge(exp, on=key, how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"]
    out = ["# Benchmark coverage", "",
           f"Source: `assistant/kb` (KB built with `python -m assistant.kb.build_kb`). "
           f"{len(exp)} combinations expected (datasets x algorithms x 3 seeds).", "",
           "| Modality | Level | Expected | SUCCESS | FALLBACK | FAILED | Missing |", "|---|---|---|---|---|---|---|"]
    for (mod, lvl), g in m.groupby(["modality", "level"]):
        c = g["esito"].value_counts()
        out.append(f"| {mod} | {lvl or '-'} | {len(g)} | {c.get('SUCCESS', 0)} | {c.get('FALLBACK', 0)} | "
                   f"{c.get('FAILED', 0)} | {c.get('MISSING', 0)} |")
    c = m["esito"].value_counts()
    out.append(f"| **total** | | {len(m)} | {c.get('SUCCESS', 0)} | {c.get('FALLBACK', 0)} | {c.get('FAILED', 0)} | "
               f"{c.get('MISSING', 0)} |")
    out += ["", "## Known exceptions (to be declared in the paper)", ""]
    for (mod, alg, ds), why in ECCEZIONI.items():
        g = m[(m.modality == mod) & (m.algorithm == alg) & (m.dataset == ds)]
        out.append(f"- {mod} / {alg} / {ds}: {why}. Outcomes: {', '.join(f'{k} {v}' for k, v in g['esito'].value_counts().items()) or 'no expected combination'}.")
    known = {(mo, a, d) for mo, a, d in ECCEZIONI}
    # smote_variants oversamplers: FAILED = the library did not produce synthetic rows comparable with the input
    # (no new rows, data returned unchanged or in a reduced space): a limit of the method, not a fault
    sv_fail = m[(m["esito"] == "FAILED") & m["algorithm"].str.startswith("sv-")]
    out += ["", f"## smote_variants oversamplers without synthetic rows ({len(sv_fail)} FAILED runs)", "",
            "FAILED = the library did not produce synthetic rows comparable with the input (no new rows, "
            "data returned unchanged or filtered, or internal dimensionality reduction). Per algorithm (FAILED out of expected runs):", ""]
    sv_all = m[m["algorithm"].str.startswith("sv-")]
    for a_, g in sv_fail.groupby("algorithm"):
        out.append(f"- {a_}: {len(g)} of {int((sv_all.algorithm == a_).sum())}")
    never = [a_ for a_, g in sv_all.groupby("algorithm") if not g["esito"].isin(["SUCCESS", "FALLBACK"]).any()]
    out += ["", "Without any successful run (not executable in the sense of the paper): " + (", ".join(sorted(never)) or "none")]
    m["_nota"] = [((r.modality, r.algorithm, r.dataset) in known) or (r.algorithm.startswith("sv-") and r.esito == "FAILED")
                  for r in m.itertuples()]
    bad = m[m["esito"].isin(["FAILED", "MISSING"]) & ~m["_nota"]]
    out += ["", f"## FAILED and missing outside the exceptions ({len(bad)})", ""]
    if bad.empty:
        out.append("None.")
    else:
        out += ["| Modality | Level | Dataset | Algorithm | Seed | Outcome |", "|---|---|---|---|---|---|"]
        out += [f"| {r.modality} | {r.level or '-'} | {r.dataset} | {r.algorithm} | {r.seed} | {r.esito} |"
                for r in bad.sort_values(key).itertuples()]
    fb = m[m["esito"] == "FALLBACK"].groupby(["modality", "algorithm"]).size()
    out += ["", "## FALLBACK (declared reimplementations)", ""]
    out += [f"- {mo} / {a}: {n} combinations" for (mo, a), n in fb.items()] or ["None."]
    if "synth_shortfall" in m:
        sf = m[(m["esito"] == "SUCCESS") & (pd.to_numeric(m["synth_shortfall"], errors="coerce") > 0)]
        out += ["", f"## SUCCESS with fewer samples than requested ({len(sf)})", ""]
        out += [f"- {r.dataset} / {r.algorithm} / s{r.seed}: {int(r.synth_shortfall)} missing" for r in sf.sort_values(key).itertuples()] or ["None."]
    out += ["", f"## KB rows outside the expected subset ({len(extra)})", "",
            "Test runs or datasets outside the subset: not counted."]
    if len(extra):
        out += [f"- {mo} / {d}: {n}" for (mo, d), n in extra.groupby(["modality", "dataset"]).size().items()]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-dir", default=str(ROOT / "assistant" / "kb"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "COVERAGE.md"))
    a = ap.parse_args(argv)
    text = build(Path(a.kb_dir))
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
