"""Extracts the English interface strings from the templates and the JavaScript files of web_ui/.

The English text is the key: web_ui/static/i18n/<lang>.json maps an English string to its translation, and
web_ui/static/site/i18n.js replaces the matching text in the page at run time. English is the source, so the
interface is unchanged for English users.

    python scripts/i18n_extract.py                 # writes scripts/i18n_strings.json
    python scripts/i18n_extract.py --count         # prints only the number of strings and characters
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web_ui"
OUT = Path(__file__).resolve().parent / "i18n_strings.json"
JS_FILES = ["static/catalog/catalog.js", "static/copilot/copilot.js", "static/evidence/evidence.js", "static/guided/guided.js",
            "static/js/assistant_chat.js", "static/site/home.js", "static/site/shared.js", "static/site/tour.js", "static/site/theme.js",
            "static/control/control.js"]
HTML_FILES = ["_sitenav.html", "_assistant_off.html", "assistant_off.html", "catalog.html", "copilot.html", "evidence.html",
              "guided.html", "home.html", "control.html", "machines.html", "assistant.html"]
ATTRS = ("title", "placeholder", "aria-label", "alt", "aria-description")
CODE_WORDS = set("""div span button input select option label table thead tbody tr td th ul ol li a p h1 h2 h3 h4 details summary pre code small
b i section article header footer main nav form textarea svg path line text rect circle g polyline click change keydown keyup submit load type
class id for href src role style value checked disabled hidden name placeholder title scope colspan alert status note group tab tablist
presentation img true false null undefined none block flex grid inline auto left right center top bottom row column ok bad warn ghost
primary sm lg sel sys err bot user get post put delete json GET POST utf-8 application content-type""".split())
LIT = re.compile(r"""(?<![\w$])(?:'((?:[^'\\\n]|\\.)*)'|"((?:[^"\\\n]|\\.)*)")""")
# Texts that the server sends (category and section names) and that no template or script contains.
EXTRA = ["Tables", "Time series", "Graphs", "AI assistant", "Guided path", "Catalog", "Benchmarking", "Control room",
         "Home", "Language", "Light mode", "Dark mode", "Page guide", "Skip", "Back", "Next", "Finish"]


def css_vocab() -> set[str]:
    v: set[str] = set()
    css_dirs = ("catalog", "control", "copilot", "css", "evidence", "guided", "site")     # fixed list: the result must not depend on other files
    files = [f for d in css_dirs for f in sorted((WEB / "static" / d).glob("*.css"))] + [WEB / "templates" / n for n in HTML_FILES]
    for f in files:
        if not f.is_file():
            continue
        t = f.read_text(encoding="utf-8", errors="ignore")
        v.update(re.findall(r"[.#]([A-Za-z_][\w-]*)", t))
        for m in re.finditer(r'class="([^"]*)"', t):
            v.update(m.group(1).split())
    return v


def is_prose(s: str, vocab: set[str], single_ok: bool) -> bool:
    s = s.strip()
    if len(s) < 3 or not re.search(r"[A-Za-z]{2}", s):
        return False
    if re.fullmatch(r"[A-Z0-9_]{2,}|[a-z0-9]+(_[a-z0-9]+)+", s):
        return False                                    # technical codes
    if re.match(r"^(/|#|\.|https?:|data:|\w+://|[\w.-]+\.(js|css|json|csv|npz|png))", s) or re.search(r"[{}]|=>|\$\{|\\u|[=<>]{2}", s):
        return False
    words = re.findall(r"[A-Za-z']+", s)
    if all(w in CODE_WORDS or w.lower() in CODE_WORDS or w in vocab or w.lower() in vocab for w in words):
        return False
    if " " not in s:
        # a single word is a label only if it is capitalised plain text (e.g. "Utility"); never an identifier
        return single_ok and bool(re.fullmatch(r"[A-Z][a-z]{2,20}", s))
    if re.fullmatch(r"[a-z]+[A-Z]\w*", s) or ("-" in s and " " not in s):
        return False
    return len(words) >= 2


class TextGrab(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        for k, v in attrs:
            if k in ATTRS and v and "{{" not in v:
                self.out.append(v)

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            t = re.sub(r"\s+", " ", data).strip()
            if t and "{{" not in t and "{%" not in t:
                self.out.append(t)


def extract() -> list[str]:
    vocab = css_vocab()
    found: dict[str, None] = {e: None for e in EXTRA}
    for f in sorted((ROOT / "catalog_info").glob("algorithms_*.json")) + sorted((ROOT / "catalog_info").glob("datasets_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))          # descriptions of the catalogue algorithms and datasets
        items = d if isinstance(d, list) else d.get("algorithms", d.get("datasets", d))
        for a in (items.values() if isinstance(items, dict) else items):
            if isinstance(a, dict):
                for field in ("what", "good_for", "avoid_when", "source", "uses"):
                    v = a.get(field)
                    if isinstance(v, str) and len(v.split()) >= 3:
                        found[re.sub(r"\s+", " ", v).strip()] = None
    sys.path.insert(0, str(ROOT))
    from assistant.catalog import get_catalog          # entries as the Catalog page receives them (descriptions written in Python code)

    def walk(o, key=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, k)
        elif isinstance(o, list):
            for v in o:
                walk(v, key)
        elif isinstance(o, str):
            v = re.sub(r"\s+", " ", o).strip()
            if len(v.split()) >= 3 and (key not in ("name", "label", "title") or " " in v) and key not in ("key", "id", "module", "worker", "path") and                     not re.search(r'[:,] "|Reference:|^Oversampling method |^[A-Z][\w.\- ]+ (?:and|et al\.)', v) and not re.fullmatch(r"[\w./\-]+", v):
                found[v] = None

    for modality in ("tabular", "ts", "graph"):
        walk(get_catalog(modality))
    pats = Path(__file__).resolve().parent / "i18n_patterns.json"    # templates with {0}, {1}: numbers and names vary
    if pats.is_file():
        found.update({t: None for t in json.loads(pats.read_text(encoding="utf-8"))})
    extra = Path(__file__).resolve().parent / "i18n_extra.json"      # texts found by scripts/i18n_harvest.py
    if extra.is_file():
        found.update({t: None for t in json.loads(extra.read_text(encoding="utf-8"))})
    for f in HTML_FILES:
        p = WEB / "templates" / f
        if not p.is_file():
            continue
        src = p.read_text(encoding="utf-8")
        g = TextGrab()
        g.feed(src)
        for t in g.out:
            if is_prose(t, set(), True):
                found[t] = None
        for m in re.finditer(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", src, re.S):
            for a, b in LIT.findall(m.group(1)):
                s = (a or b).replace("\\'", "'").replace('\\"', '"')
                if is_prose(s, vocab, False):
                    found[s] = None
    for f in JS_FILES:
        p = WEB / f
        if not p.is_file():
            continue
        for a, b in LIT.findall(p.read_text(encoding="utf-8")):
            s = (a or b).replace("\\'", "'").replace('\\"', '"').replace("\\n", "\n")
            if "<" in s and ">" in s:                   # HTML inside a JS string: take the text between the tags
                g = TextGrab()
                g.feed(s)
                for t in g.out:
                    if is_prose(t, vocab, True):
                        found[t] = None
                continue
            for part in (s.split("\n") if "\n" in s else [s]):
                if is_prose(part, vocab, True):
                    found[part.strip()] = None
    tour = WEB / "static/site/tour.js"                 # every title and text of the tour is interface text: no filtering
    if tour.is_file():
        for m in re.finditer(r"\b[tb]: '((?:[^'\\\n]|\\.)*)'", tour.read_text(encoding="utf-8")):
            found[m.group(1).replace("\\'", "'")] = None
    return sorted(found, key=lambda x: (-len(x), x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    items = extract()
    print(len(items), "strings,", sum(len(s) for s in items), "characters")
    if not a.count:
        Path(a.out).write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        print("->", a.out)
