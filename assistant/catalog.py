"""Unified catalog of the algorithms (tabular, ts, graph) with status executable/wired/described.

Sources (all read from the project files, nothing invented):
- tabular: the 20 ids of `config.CORE_ALGORITHMS` (read via AST) plus the 86 `sv-*` oversamplers of smote_variants
  (`catalog_info/smote_variants_classes.json`, see `sv_entries`); name/category/description from
  `web_ui/app.py: ALGORITHM_CATALOG` (AST), paper and repository from `Algorithms/Algorithms.md` (only for those 20);
  "executable" if the final KB (`assistant/kb/benchmark.csv`) has at least one SUCCESS or FALLBACK run for the
  modality, otherwise "described" (cannot be launched); without KB "wired" (not verified). The rows of Algorithms.md with no id in the catalog are not algorithms.
- ts/graph: `modalities.list_specs()` (catalogs written by others; if empty the catalog is empty, and this is declared).
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List

from . import config
from .kb import store

MD_ALIAS = {"ddpm": "tabddpm", "syrfd": "syrfdres"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("+", "plus"))


def _ast_assign(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return node.value
    raise KeyError(f"{name} not found in {path.name}")


def parse_algorithms_md() -> List[Dict[str, str]]:
    f = config.ROOT / "Algorithms" / "Algorithms.md"
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or set(line.replace("|", "").strip()) <= set("-: "):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[0] in ("ID", "Algorithm"):
            continue
        if c[0].isdigit() and len(c) >= 4:
            rows.append({"name": c[1], "paper": c[2], "repo": c[3], "note": ""})
        elif len(c) >= 5:
            rows.append({"name": c[0], "paper": c[2], "repo": c[3], "note": c[4]})
    return rows


SV_SOURCE = "https://github.com/analyticalmindsltd/smote_variants (MIT)"
SV_CATEGORY = "Oversampling variants"


def sv_records() -> List[Dict[str, Any]]:
    """Records of the 86 smote_variants oversamplers (scripts/gen_sv_catalog.py); [] if the file is missing."""
    import json
    f = config.ROOT / "catalog_info" / "smote_variants_classes.json"
    if not f.is_file():
        return []
    return json.loads(f.read_text(encoding="utf-8")).get("algorithms", [])


def sv_reference(rec: Dict[str, Any]) -> str:
    """Reference as written in the library source; 'Not documented' if the source has none."""
    r = rec.get("reference") or {}
    if not r.get("title"):
        return "Not documented"
    who = r.get("author", "")
    venue = r.get("journal") or r.get("booktitle") or ""
    tail = ", ".join(x for x in (venue, r.get("year", "")) if x)
    return (f"{who}: " if who else "") + f'"{r["title"]}"' + (f" ({tail})" if tail else "")


def sv_entries(done) -> List[Dict[str, Any]]:
    """Catalog entries (same format as tabular_catalog) of the smote_variants oversamplers.
    Status: executable if the KB has at least one SUCCESS/FALLBACK run, otherwise described; without KB wired."""
    out = []
    for rec in sv_records():
        k = rec["key"]
        ok = done is not None and store.canon_algo(k) in done
        st = "wired" if done is None else "executable" if ok else "described"
        cats = ", ".join(c.replace("_", " ") for c in rec.get("categories", [])) or "not documented"
        ref = sv_reference(rec)
        notes = (f"Oversampling method {rec['class']} of the smote_variants library. Reference: {ref}. "
                 f"Categories (from the library): {cats}.")
        if rec.get("optional_deps"):
            notes += " Needs: " + ", ".join(rec["optional_deps"]) + "."
        out.append({"key": k, "modality": "tabular", "name": rec["class"], "status": st, "strategy": SV_CATEGORY,
                    "task": "generation/oversampling (minority class)", "needs_gpu": False,
                    "paper": ref, "source": SV_SOURCE, "notes": notes, "tags": [],
                    "status_source": "assistant/kb/benchmark.csv (at least one SUCCESS/FALLBACK run)" if ok
                    else "knowledge base missing (status not verified)" if done is None
                    else "assistant/kb/benchmark.csv (no completed run: described only)"})
    return out


OV_CATEGORY = "More oversampling variants"


def ov_records() -> List[Dict[str, Any]]:
    """Records of the extra `ov-*` oversamplers (catalog_info/os_extra_classes.json, T1 of PIANO_ESPANSIONE.md); [] if missing."""
    import json
    f = config.ROOT / "catalog_info" / "os_extra_classes.json"
    if not f.is_file():
        return []
    return json.loads(f.read_text(encoding="utf-8")).get("algorithms", [])


def ov_entries(done) -> List[Dict[str, Any]]:
    """Catalog entries of the extra oversamplers. Status: executable if the KB has at least one SUCCESS/FALLBACK run."""
    out = []
    for rec in ov_records():
        k = rec["key"]
        ok = done is not None and store.canon_algo(k) in done
        st = "wired" if done is None else "executable" if ok else "described"
        cats = ", ".join(c.replace("_", " ") for c in rec.get("categories", [])) or "not documented"
        ref = sv_reference(rec)
        notes = (f"Oversampling method {rec['class']}. Reference: {ref}. Categories: {cats}. "
                 f"Code: {rec.get('package', 'n/a')}; licence: {rec.get('license', 'n/a')}.")
        if rec.get("optional_deps"):
            notes += " Needs: " + ", ".join(rec["optional_deps"]) + "."
        out.append({"key": k, "modality": "tabular", "name": rec["class"], "status": st, "strategy": OV_CATEGORY,
                    "task": "generation/oversampling (minority class)", "needs_gpu": False,
                    "paper": ref, "source": rec.get("source", "n/a"), "license": rec.get("license", "n/a"), "package": rec.get("package", "n/a"),
                    "notes": notes, "tags": [],
                    "status_source": "assistant/kb/benchmark.csv (at least one SUCCESS/FALLBACK run)" if ok
                    else "knowledge base missing (status not verified)" if done is None
                    else "assistant/kb/benchmark.csv (no completed run: described only)"})
    return out


GX_CATEGORY = "More generative models"


def gx_records() -> List[Dict[str, Any]]:
    """Records of the extra tabular generative models `gx-*` (catalog_info/gen_extra_classes.json, T2 of PIANO_ESPANSIONE.md); [] if missing."""
    import json
    f = config.ROOT / "catalog_info" / "gen_extra_classes.json"
    if not f.is_file():
        return []
    return json.loads(f.read_text(encoding="utf-8")).get("algorithms", [])


def gx_entries(done) -> List[Dict[str, Any]]:
    """Catalog entries of the extra generative models. Status: executable if the KB has at least one SUCCESS/FALLBACK run."""
    out = []
    for rec in gx_records():
        k = rec["key"]
        ok = done is not None and store.canon_algo(k) in done
        st = "wired" if done is None else "executable" if ok else "described"
        cats = rec.get("categories", [])
        ref = sv_reference(rec)
        notes = (f"Generative method {rec['class']}. Reference: {ref}. Categories: {', '.join(cats) or 'not documented'}. "
                 f"Code: {rec.get('package', 'n/a')}; licence: {rec.get('license', 'n/a')}. {rec.get('notes', '')}").strip()
        tags = ["fairness"] if "fairness" in cats else (["privacy"] if ("privacy" in cats or "differential privacy" in cats) else [])
        out.append({"key": k, "modality": "tabular", "name": rec["class"], "status": st, "strategy": GX_CATEGORY,
                    "task": "generation (minority class)", "needs_gpu": False,
                    "paper": ref, "source": rec.get("source", "n/a"), "license": rec.get("license", "n/a"), "package": rec.get("package", "n/a"),
                    "notes": notes, "tags": tags,
                    "status_source": "assistant/kb/benchmark.csv (at least one SUCCESS/FALLBACK run)" if ok
                    else "knowledge base missing (status not verified)" if done is None
                    else "assistant/kb/benchmark.csv (no completed run: described only)"})
    return out


def tabular_catalog() -> Dict[str, Any]:
    """Tabular catalog = the 20 ids of `config.CORE_ALGORITHMS` + the 86 sv-* oversamplers. Status from the final KB: executable if
    there is at least one SUCCESS/FALLBACK run for the tabular modality, otherwise described (never launchable)."""
    warnings: List[str] = []
    try:
        keys = list(ast.literal_eval(_ast_assign(config.ROOT / "config.py", "CORE_ALGORITHMS")))
    except Exception as e:  # noqa: BLE001
        return {"algorithms": [], "warnings": [f"tabular catalog unreadable: {type(e).__name__}: {e}"]}
    try:
        ui = {d["id"]: d for d in ast.literal_eval(_ast_assign(config.ROOT / "web_ui" / "app.py", "ALGORITHM_CATALOG"))}
    except Exception as e:  # noqa: BLE001
        ui = {}
        warnings.append(f"ALGORITHM_CATALOG in web_ui/app.py unreadable ({type(e).__name__}): names/categories missing")
    try:
        md = parse_algorithms_md()
    except Exception as e:  # noqa: BLE001
        md = []
        warnings.append(f"Algorithms.md unreadable ({type(e).__name__}): papers missing")
    md_by = {_norm(r["name"]): r for r in md}
    done = store.completed_algos("tabular")
    if done is None:
        warnings.append("knowledge base (assistant/kb/benchmark.csv) not found: status cannot be verified, "
                        "all algorithms are reported as wired")
    out = []
    for k in keys:
        u = ui.get(k, {})
        m = md_by.get(_norm(MD_ALIAS.get(k, k)), {})
        desc = u.get("desc", "")
        paper = m.get("paper", "")
        tags = []
        if "fair" in (desc + u.get("name", "")).lower():
            tags.append("fairness")
        if "privacy" in desc.lower() or "privately" in paper.lower():
            tags.append("privacy")
        if u.get("category") == "Constraint-Aware":
            tags.append("constraints")
        ok = done is not None and store.canon_algo(k) in done
        st = "wired" if done is None else "executable" if ok else "described"
        out.append({"key": k, "modality": "tabular", "name": u.get("name", k),
                    "status": st,
                    "strategy": u.get("category", "n/a"), "task": "generation/oversampling (minority class)",
                    "needs_gpu": None, "paper": paper or "not found in Algorithms.md",
                    "source": m.get("repo", "") or "n/a", "notes": desc, "tags": tags,
                    "status_source": "assistant/kb/benchmark.csv (at least one SUCCESS/FALLBACK run)" if ok
                    else "knowledge base missing (status not verified)" if done is None
                    else "assistant/kb/benchmark.csv (no completed run: described only)"})
    out += sv_entries(done)
    out += ov_entries(done)
    out += gx_entries(done)
    return {"algorithms": out, "warnings": warnings}


def modality_catalog(modality: str) -> Dict[str, Any]:
    try:
        import modalities
        specs = modalities.list_specs(modality)
    except Exception as e:  # noqa: BLE001
        return {"algorithms": [], "warnings": [f"modalities could not be loaded: {type(e).__name__}: {e}"]}
    out = []
    for s in specs:
        out.append({"key": s.key, "modality": modality, "name": s.name, "status": s.status, "strategy": s.strategy,
                    "task": s.task, "needs_gpu": s.needs_gpu, "paper": s.paper or "n/a", "source": s.source or "n/a",
                    "notes": s.notes, "tags": [], "license": (s.license.replace("nessuna licenza", "no license") if isinstance(s.license, str) else s.license), "status_source": "modalities.list_specs()",
                    "level": (s.extra.get("level") or ("node" if s.key.startswith("nl_") else "graph")) if modality == "graph" else None})
    w = [] if out else [f"catalog '{modality}' is empty for now (catalogs are being written by other agents)"]
    return {"algorithms": out, "warnings": w}


def get_catalog(modality: str) -> Dict[str, Any]:
    if modality not in config.MODALITIES:
        raise ValueError(f"unknown modality: {modality!r}; allowed: {config.MODALITIES}")
    cat = tabular_catalog() if modality == "tabular" else modality_catalog(modality)
    try:  # verified citations (catalog_info/citations.json) replace missing or vague paper/code fields
        cit = json.loads((config.ROOT / "catalog_info" / "citations.json").read_text(encoding="utf-8"))["algorithms"]
        for a in cat["algorithms"]:
            c = cit.get(a["key"])
            if c:
                a["paper"], a["source"] = c["paper"], c["code"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        from .kb import user_store
        have = {a["key"] for a in cat["algorithms"]}
        for u in user_store.load_algorithms():
            if u.get("modality") == modality and u["key"] not in have:
                cat["algorithms"].append({"key": u["key"], "modality": modality, "name": u.get("name") or u["key"], "status": u.get("status", "described"),
                                          "strategy": "user algorithm", "task": None, "needs_gpu": False if u.get("dir") else None, "paper": "n/a", "source": "user", "dir": u.get("dir"), "requirements": u.get("requirements") or [],
                                          "notes": u.get("description", ""), "tags": ["user"], "license": u.get("license") or "n/a", "level": None})
    except Exception:  # noqa: BLE001  the user layer never breaks the catalog
        pass
    return cat


def find(modality: str, key: str) -> Dict[str, Any]:
    key = (key or "").lower().strip()
    for a in get_catalog(modality)["algorithms"]:
        if a["key"] == key:
            return a
    import difflib
    here = [a["key"] for a in get_catalog(modality)["algorithms"]]
    other = [f"{m}: {a['key']}" for m in config.MODALITIES if m != modality for a in get_catalog(m)["algorithms"] if a["key"] == key]
    close = difflib.get_close_matches(key, here, n=4, cutoff=0.6)
    hint = (f"; it exists in another modality ({other[0]})" if other else "") + (f"; similar names here: {', '.join(close)}" if close else "")
    raise KeyError(f"algorithm {key!r} not in the '{modality}' catalog{hint}")
