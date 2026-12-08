"""Lists the English texts that the running interface shows and that are not yet in scripts/i18n_strings.json.

Texts that the extractor cannot see because the page builds them from several pieces (a sentence split around a link, or
a server message) appear here. Run the interface on PORT (default 5291), then:

    python scripts/i18n_harvest.py                 # prints the missing texts
    python scripts/i18n_harvest.py --write         # adds them to scripts/i18n_extra.json (read by i18n_extract.py)

Needs playwright and Chrome. Texts of the catalogue descriptions and of the machines page are data, not interface, and are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES = ["/", "/guided", "/evidence", "/copilot", "/control", "/assistant"]
JS = """() => { const out = []; const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (w.nextNode()) { const n = w.currentNode, p = n.parentElement; if (!p || /SCRIPT|STYLE|CODE|PRE|TEXTAREA/.test(p.nodeName)) continue;
    if (p.closest('[data-no-i18n]')) continue; const t = n.nodeValue.replace(/\\s+/g, ' ').trim(); if (t) out.push(t); }
  document.querySelectorAll('[title],[placeholder],[aria-label]').forEach(e => ['title','placeholder','aria-label'].forEach(a => { const v = e.getAttribute(a); if (v) out.push(v); }));
  return out; }"""


def main() -> int:
    import os
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--port", default=os.environ.get("PORT", "5291"))
    a = ap.parse_args()
    known = set(json.loads((HERE / "i18n_strings.json").read_text(encoding="utf-8")))
    extra_file = HERE / "i18n_extra.json"
    extra = json.loads(extra_file.read_text(encoding="utf-8")) if extra_file.exists() else []
    found: dict[str, None] = {}
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page()
        for path in PAGES:
            pg.goto(f"http://127.0.0.1:{a.port}{path}", wait_until="networkidle")
            pg.wait_for_timeout(800)
            for t in pg.evaluate(JS):
                if len(t.split()) >= 3 and t not in known and t not in extra and not re.search(r"\d", t):
                    found[t] = None
        br.close()
    for t in found:
        print(repr(t[:140]))
    if a.write and found:
        extra_file.write_text(json.dumps(sorted(set(extra) | set(found)), ensure_ascii=False, indent=1), encoding="utf-8")
        print(len(found), "texts added to", extra_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
