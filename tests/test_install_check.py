"""Installation check: requirements per algorithm, warning in the recommender, refusal of a run that cannot start."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from assistant import install_check

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def fake_root(tmp_path, monkeypatch):
    monkeypatch.setattr(install_check, "ROOT", tmp_path)
    return tmp_path


def test_requirements_cover_all_210_algorithms():
    req = install_check.requirements()
    assert len(req) == 210
    assert sum(k.startswith("tabular:") for k in req) == 122
    assert sum(k.startswith("ts:") for k in req) == 43
    assert sum(k.startswith("graph:") for k in req) == 45


def test_requirements_file_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_requirements.py"), "--check"], capture_output=True)
    assert r.returncode == 0, "regenerate with: python scripts/gen_requirements.py"


def test_missing_code_and_environment(fake_root):
    m = install_check.missing("tabular", "tabsyn")
    assert {(x["kind"], x["name"]) for x in m} == {("env", "tabular"), ("code", "tabsyn-main")}
    assert "run scripts/fetch_algorithms.py" in install_check.explain("tabular", "tabsyn")


def test_installed_nothing_missing(fake_root):
    (fake_root / "envs" / "tabular").mkdir(parents=True)
    (fake_root / "Algorithms" / "tabsyn-main").mkdir(parents=True)
    assert install_check.missing("tabular", "tabsyn") == []
    assert install_check.explain("tabular", "tabsyn") == ""


def test_code_that_cannot_be_rebuilt_says_how_to_get_it(fake_root):
    (fake_root / "envs" / "tabular").mkdir(parents=True)
    for k, folder in (("syrfd", "SyRFDRes"), ("smote-cdnn", "SMOTE-CDNN-main"), ("ddpm", "tab-ddpm-main"), ("tvae", "tab-ddpm-main")):
        m = install_check.missing("tabular", k)
        assert [x["name"] for x in m] == [folder], k
        assert m[0]["how"] == install_check.MANUAL[folder]


def test_own_implementations_need_no_third_party_code(fake_root):
    assert [x["kind"] for x in install_check.missing("ts", "jitter")] == []      # env main, no folder
    assert [x["kind"] for x in install_check.missing("tabular", "kamino")] == ["env"]


def test_run_that_cannot_start_is_refused_with_the_reason(fake_root):
    from assistant.tools import _validate_run
    with pytest.raises(ValueError) as e:
        _validate_run({"modality": "tabular", "algorithms": ["syrfd"], "datasets": ["adult_min"]})
    assert "SyRFDRes" in str(e.value) or "adult_min" in str(e.value)
