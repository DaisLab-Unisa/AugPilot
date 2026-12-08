"""Interface languages: every language file has the same keys as the extracted English strings, no empty translation,
and the {placeholders} of a string are kept."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
I18N = ROOT / "web_ui" / "static" / "i18n"
LANGS = ("it", "fr", "de", "es", "zh", "ar")
STRINGS = json.loads((ROOT / "scripts" / "i18n_strings.json").read_text(encoding="utf-8"))


def test_extracted_strings_are_up_to_date(tmp_path):
    out = tmp_path / "s.json"
    env = {k: v for k, v in os.environ.items() if k not in ("AUGPILOT_KB_DIR", "ASSISTANT_BACKEND")}      # conftest hides the knowledge base; the catalogue texts depend on it
    subprocess.run([sys.executable, str(ROOT / "scripts" / "i18n_extract.py"), "--out", str(out)], check=True, capture_output=True, env=env)
    assert set(json.loads(out.read_text(encoding="utf-8"))) == set(STRINGS), "run: python scripts/i18n_extract.py"      # order is irrelevant: the export rewrites a few words


@pytest.mark.parametrize("lang", LANGS)
def test_language_file_matches_strings(lang):
    d = json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
    assert set(d) == set(STRINGS), f"{lang}: run python scripts/i18n_translate.py"
    assert not [k for k, v in d.items() if not str(v).strip()]


@pytest.mark.parametrize("lang", LANGS)
def test_placeholders_are_kept(lang):
    d = json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
    ph = re.compile(r"\{[^{}]+\}|%[sd]")
    bad = [k for k, v in d.items() if sorted(ph.findall(k)) != sorted(ph.findall(v))]
    assert not bad, bad[:3]


def test_pages_load_the_translator_and_the_selector_style():
    from web_ui import app as webapp
    webapp.app.config["TESTING"] = True
    c = webapp.app.test_client()
    for path in ("/", "/guided", "/catalog", "/evidence"):
        assert "site/i18n.js" in c.get(path).get_data(as_text=True), path
    assert c.get("/static/i18n/fr.json").status_code == 200
    assert c.get("/static/i18n/en.json").status_code == 404      # English is the source: no dictionary
