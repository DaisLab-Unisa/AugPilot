"""Translates the English interface strings (scripts/i18n_strings.json) with DeepL into web_ui/static/i18n/<lang>.json.

    python scripts/i18n_translate.py --dry-run          # characters still to translate, no API call
    python scripts/i18n_translate.py                    # translates what is not in the cache and writes the files
    python scripts/i18n_translate.py --langs IT FR      # only some languages

API keys: environment variables DEEPL_API_KEY and DEEPL_API_KEY_2 (on Windows they are also read from the user
environment in the registry). The second key is used when the first has too little quota left. Keys are never
printed or stored. Translations are cached in scripts/.i18n_cache.json (not versioned), so a string is translated once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRINGS = HERE / "i18n_strings.json"
CACHE = HERE / ".i18n_cache.json"
OUT = HERE.parent / "web_ui" / "static" / "i18n"
CODES = {"IT": "IT", "FR": "FR", "ES": "ES", "DE": "DE", "ZH": "ZH-HANS", "AR": "AR"}
# Names that are not translated: the system, algorithms, metrics, acronyms.
FIXED = ["AugPilot", "SMOTE", "GPU", "CPU", "CSV", "ARF", "TVAE", "CTGAN", "Kamino", "SyRFDRes", "GOGGLE", "CasTGAN", "TabFairGAN",
         "TabDDPM", "TabSyn", "TabDiff", "Ollama", "Claude", "PyTorch", "TensorFlow", "JSON", "API"]
PLACEHOLDER = re.compile(r"\{[^{}]+\}|%[sd]")
# Technical names inside a sentence (CutMix, DataSynthesizer, PostgreSQL, sv-smote, total_mem_peak_mb); compound words such as time-series are translated are never translated.
NAME = re.compile(r"(?<![\w<>])(?:[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|(?:sv|ov|gx)-[A-Za-z0-9-]+)(?![\w<>])")


def keys() -> list[str]:
    out = []
    for name in ("DEEPL_API_KEY", "DEEPL_API_KEY_2"):
        v = os.environ.get(name)
        if not v and sys.platform == "win32":
            try:
                import winreg
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                    v = winreg.QueryValueEx(k, name)[0]
            except OSError:
                v = None
        if v:
            out.append(v.strip())
    return out


def protect(t: str) -> str:
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = PLACEHOLDER.sub(lambda m: f"<x>{m.group(0)}</x>", t)
    t = NAME.sub(lambda m: f"<x>{m.group(0)}</x>" if "<x>" not in t[max(0, m.start() - 3):m.start()] else m.group(0), t)
    for w in FIXED:
        t = re.sub(rf"(?<![\w>]){re.escape(w)}(?![\w<])", f"<x>{w}</x>", t)
    return t


def restore(t: str) -> str:
    t = re.sub(r"</?x>", "", t)
    return t.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


# Informal "tu/du" everywhere (decision of 2026-12-07): DeepL formality "prefer_less" where the language supports it.
# The cache key carries the tag, so strings translated before in the formal register are translated again.
INFORMAL = {"IT", "FR", "DE", "ES"}


# One term per concept: replacements applied to the machine translations (not to the manual corrections).
TERMS = {"FR": [(r"\bjeux de données\b", "ensembles de données"), (r"\bJeux de données\b", "Ensembles de données"),
                 (r"\bjeu de données\b", "ensemble de données"), (r"\bJeu de données\b", "Ensemble de données")]}


def ckey(lang: str, text: str) -> str:
    tag = "|tu" if lang.upper() in INFORMAL else ""
    return hashlib.sha1(f"EN|{lang}{tag}|{text}".encode("utf8")).hexdigest()


_ov = Path(__file__).resolve().parent / "i18n_overrides.json"
OVERRIDES = json.loads(_ov.read_text(encoding="utf-8")) if _ov.is_file() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(CODES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-only", action="store_true", help="no API call: write the files from the cache (strings not yet translated informally keep the formal translation)")
    a = ap.parse_args()
    texts = json.loads(STRINGS.read_text(encoding="utf8"))
    cache = json.loads(CACHE.read_text(encoding="utf8")) if CACHE.exists() else {}
    todo = {lg: [t for t in texts if ckey(lg, t) not in cache] for lg in (x.upper() for x in a.langs)}
    print(f"strings: {len(texts)} | characters still to translate: {sum(len(t) for v in todo.values() for t in v)}")
    for lg, v in todo.items():
        print(f"  {lg}: {len(v)} strings, {sum(len(t) for t in v)} characters")
    if not a.dry_run and not a.write_only and any(todo.values()):
        import deepl
        ks = keys()
        if not ks:
            sys.exit("no DeepL key found (DEEPL_API_KEY / DEEPL_API_KEY_2)")
        tr = [deepl.Translator(k) for k in ks]

        def left(t):
            u = t.get_usage().character
            return (u.limit - u.count) if u.valid else 10 ** 12

        for i, t in enumerate(tr):
            print(f"key {i + 1}: {left(t)} characters left")

        def pick(n):
            for t in tr:
                if left(t) >= n:
                    return t
            sys.exit(f"DeepL quota is not enough for {n} characters: stopping")

        for lg, v in todo.items():
            for i in range(0, len(v), 40):
                block = v[i:i + 40]
                t = pick(sum(len(x) for x in block))
                res = t.translate_text([protect(x) for x in block], source_lang="EN", target_lang=CODES[lg],
                                       tag_handling="xml", ignore_tags=["x"],
                                       **({"formality": "prefer_less"} if lg.upper() in INFORMAL else {}))
                for x, r in zip(block, res):
                    cache[ckey(lg, x)] = restore(r.text)
                CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf8")
            print(f"{lg}: done")
    if a.dry_run:
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for lg in (x.upper() for x in a.langs):
        old = lambda t: hashlib.sha1(f"EN|{lg}|{t}".encode("utf8")).hexdigest()      # formal translation, kept until the informal one exists
        d = {t: (cache[ckey(lg, t)] if ckey(lg, t) in cache else cache[old(t)]) for t in texts if ckey(lg, t) in cache or old(t) in cache}
        if lg.upper() == "ZH":
            d = {k: v.replace("您", "你") for k, v in d.items()}      # informal register (DeepL has no formality option for Chinese)
        d.update({k: v for k, v in OVERRIDES.get(lg.lower(), {}).items() if k in texts})      # manual corrections of machine translations
        for x, y in TERMS.get(lg.upper(), []):      # one term per concept in each language
            d = {k: re.sub(x, y, v) for k, v in d.items()}
        if lg.upper() == "ZH":
            d = {k: v.replace("您", "你") for k, v in d.items()}      # also in the manual corrections
        if lg.upper() == "FR":                                         # a graph (network) is "graphe"; "graphique" is a chart
            for x, y in ((r"\bdonnées graphiques\b", "données de graphes"), (r"\bgraphiques\b", "graphes"), (r"\bGraphiques\b", "Graphes"),
                         (r"\bgraphique\b", "graphe"), (r"\bGraphique\b", "Graphe")):
                d = {k: (re.sub(x, y, v) if re.search(r"\bgraph", k, re.I) and not re.search(r"chart|plot", k, re.I) else v) for k, v in d.items()}
        if lg.upper() == "FR":                                         # French typography: no-break space before ":"
            d = {k: (v if k.lstrip().startswith("(") else re.sub(r"(?<=[^\s\d/:\u00a0]):(?=\s|$)", "\u00a0:", v)) for k, v in d.items()}
        (OUT / f"{lg.lower()}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8")
        print(f"{lg}: {len(d)} strings -> {OUT / (lg.lower() + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
