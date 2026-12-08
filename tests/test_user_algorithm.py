"""Algorithms supplied by the user: registered with confirmation, run in a child process, results in the same format as the others."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOOD = "import pandas as pd\n\ndef augment(df, label_col, n_new, seed):\n    new = df[df[label_col] == df[label_col].value_counts().idxmin()].sample(n_new, replace=True, random_state=seed)\n    return new\n"
BAD = "def augment(df, label_col, n_new, seed):\n    raise RuntimeError('boom')\n"


def _run(tmp_path, code, extra=()):
    algo = tmp_path / "algo"
    algo.mkdir()
    (algo / "augment.py").write_text(code, encoding="utf-8")
    dd = tmp_path / "data"
    dd.mkdir()
    pd.DataFrame({"a": range(10), "b": range(10), "y": [0] * 8 + [1] * 2}).to_csv(dd / "toy.csv", index=False)
    cmd = [sys.executable, str(ROOT / "run_user_algorithm.py"), "--algorithm", "mine", "--algo-dir", str(algo), "--datasets", "toy",
           "--datasets-dir", str(dd), "--augmented-dir", str(tmp_path / "aug"), "--results-dir", str(tmp_path / "res"), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    res = pd.concat([pd.read_csv(f) for f in (tmp_path / "res").glob("augmentation_benchmark_*.csv")])
    return r, res


def test_runner_success_writes_rows_and_result(tmp_path):
    r, res = _run(tmp_path, GOOD)
    assert "SUCCESS: mine on toy" in r.stdout
    row = res.iloc[0]
    assert row["status"] == "SUCCESS" and row["n_orig"] == 10 and row["n_augmented"] == 6           # 8 - 2 minority rows missing
    assert len(pd.read_csv(tmp_path / "aug" / "mine" / "toy_augmented.csv")) == 6


def test_runner_reports_failure_without_crashing(tmp_path):
    r, res = _run(tmp_path, BAD)
    assert "FAILED: mine on toy" in r.stdout and res.iloc[0]["status"] == "FAILED" and "boom" in res.iloc[0]["error_message"]


def test_runner_time_limit(tmp_path):
    r, res = _run(tmp_path, "import time\n\ndef augment(df, label_col, n_new, seed):\n    time.sleep(30)\n", ["--timeout", "2"])
    assert res.iloc[0]["status"] == "FAILED" and "time limit" in res.iloc[0]["error_message"]


def test_registered_runnable_algorithm_needs_confirmation_and_builds_the_runner_command(monkeypatch, tmp_path):
    from assistant import tools
    from assistant.kb import user_store
    kb = tmp_path / "kb"
    kb.mkdir()
    pd.DataFrame([dict(id="a", modality="tabular", level="", dataset="d1", algorithm="smote", seed=0, epochs=1, status="SUCCESS", time_s=1.0, fd_JS_mean=0.1)]
                 ).to_csv(kb / "benchmark.csv", index=False)
    monkeypatch.setenv("AUGPILOT_KB_DIR", str(kb))
    monkeypatch.setenv("AUGPILOT_USER_KB_DIR", str(tmp_path / "ukb"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "augment.py").write_text(GOOD, encoding="utf-8")
    (src / "README.md").write_text("An oversampling method that duplicates minority rows, long enough to be a description.", encoding="utf-8")
    ctx = tools.ToolContext()
    r = tools.dispatch(ctx, "register_algorithm", {"modality": "tabular", "path": str(src), "key": "dup"})
    assert r["plan"]["status"] == "executable"
    assert tools.execute_pending(ctx, r["pending_id"], True)["status"] == "registered"
    saved = user_store.load_algorithms()[0]
    assert Path(saved["dir"], "augment.py").is_file() and "source_path" not in saved
    run = tools.dispatch(ctx, "run_augmentation", {"modality": "tabular", "algorithms": ["dup"], "datasets": ["iris0_min"]})
    assert run["status"] == "needs_confirmation" and "user" in run["reason"] and "user_algo_dirs" not in run["plan"]
    cmd = tools._build_cmd(ctx.pending[run["pending_id"]]["args"])
    assert "run_user_algorithm.py" in cmd[1] and "dup" in cmd
    with pytest.raises(ValueError):
        tools._validate_run({"modality": "tabular", "algorithms": ["dup", "smote"], "datasets": ["iris0_min"]})
