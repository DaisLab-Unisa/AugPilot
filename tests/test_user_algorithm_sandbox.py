"""Algorithms supplied by the user: isolation of the child process, checks on the archive, dedicated environment,
benchmark evaluation and the time-series and graph interfaces."""
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOOD = "import pandas as pd\n\ndef augment(df, label_col, n_new, seed):\n    return df[df[label_col] == df[label_col].value_counts().idxmin()].sample(n_new, replace=True, random_state=seed)\n"


def _tab(tmp_path, code, extra=(), env=None):
    algo = tmp_path / "algo"
    algo.mkdir(exist_ok=True)
    (algo / "augment.py").write_text(code, encoding="utf-8")
    dd = tmp_path / "data"
    dd.mkdir(exist_ok=True)
    pd.DataFrame({"a": range(10), "b": range(10), "y": [0] * 8 + [1] * 2}).to_csv(dd / "toy.csv", index=False)
    cmd = [sys.executable, str(ROOT / "run_user_algorithm.py"), "--algorithm", "mine", "--algo-dir", str(algo), "--datasets", "toy",
           "--datasets-dir", str(dd), "--augmented-dir", str(tmp_path / "aug"), "--results-dir", str(tmp_path / "res"), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
    res = pd.concat([pd.read_csv(f) for f in (tmp_path / "res").glob("augmentation_benchmark_*.csv")])
    return r, res


def test_child_gets_no_secrets_and_works_in_a_temporary_folder(tmp_path):
    code = ("import os\n\ndef augment(df, label_col, n_new, seed):\n"
            "    leaked = [k for k in os.environ if 'KEY' in k or 'TOKEN' in k]\n"
            "    if leaked: raise RuntimeError('leaked ' + ','.join(leaked))\n"
            f"    if os.path.abspath(os.getcwd()).startswith({str(ROOT)!r}): raise RuntimeError('cwd in the repository')\n"
            "    open('scratch.txt', 'w').write('x')\n"
            "    return df.head(n_new)\n")
    env = dict(os.environ, AUGPILOT_FAKE_API_KEY="secret", SOME_TOKEN="t")
    r, res = _tab(tmp_path, code, env=env)
    assert res.iloc[0]["status"] == "SUCCESS", res.iloc[0]["error_message"]
    assert not list(tmp_path.rglob("scratch.txt"))            # the working folder is removed after the run


def test_not_sandboxed_without_docker_is_said(tmp_path):
    r, res = _tab(tmp_path, GOOD)
    if not __import__("shutil").which("docker"):
        assert "not sandboxed" in r.stdout and res.iloc[0]["sandbox"] == "none"


def test_memory_limit_stops_the_child(tmp_path):
    code = "import time\n\ndef augment(df, label_col, n_new, seed):\n    b = bytearray(600 * 2 ** 20)\n    time.sleep(20)\n    return df\n"
    r, res = _tab(tmp_path, code, ["--mem-mb", "200", "--timeout", "60"])
    assert res.iloc[0]["status"] == "FAILED" and "memory limit" in res.iloc[0]["error_message"]


def test_docker_command_has_no_network_and_read_only_mounts(monkeypatch, tmp_path):
    from assistant.kb import sandbox
    cmd = sandbox.docker_cmd("img", {str(tmp_path / "algo"): "/algo", str(tmp_path / "out"): "/out:rw"}, ["python", "x.py"], mem_mb=512)
    s = " ".join(cmd)
    assert "--network none" in s and "--memory 512m" in s and "--read-only" in s and "/algo:ro" in s and "/out:rw" in s
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: None)
    assert sandbox.mode("img") == "process" and not sandbox.docker_available()
    env = sandbox.child_env(tmp_path)
    assert env["PYTHONNOUSERSITE"] == "1" and not any("KEY" in k for k in env)


def _zip(path, entries):
    with zipfile.ZipFile(path, "w") as z:
        for name, data, attr in entries:
            i = zipfile.ZipInfo(name)
            if attr:
                i.external_attr = attr
            z.writestr(i, data)
    return path


@pytest.mark.parametrize("entries", [
    [("../evil.py", "x", 0)],
    [("/abs.py", "x", 0)],
    [("link", "target", (stat.S_IFLNK | 0o777) << 16)],
    [("pkg/startup.pth", "import os", 0)],
])
def test_dangerous_archives_are_refused(tmp_path, entries):
    from assistant.kb import algo_intake
    z = _zip(tmp_path / "a.zip", [("augment.py", "def augment(df, label_col, n_new, seed): pass", 0), *entries])
    with pytest.raises(ValueError):
        algo_intake.analyze(str(z))
    with pytest.raises(ValueError):
        algo_intake.install(str(z), "k", tmp_path / "dest")


def test_zip_bomb_and_too_many_files_are_refused(monkeypatch, tmp_path):
    from assistant.kb import algo_intake
    z = _zip(tmp_path / "big.zip", [("augment.py", "def augment(df, label_col, n_new, seed): pass", 0), ("zeros.bin", "0" * 3_000_000, 0)])
    monkeypatch.setattr(algo_intake, "MAX_UNZIPPED_MB", 1)
    with pytest.raises(ValueError, match="MB"):
        algo_intake.analyze(str(z))
    monkeypatch.setattr(algo_intake, "MAX_UNZIPPED_MB", 200)
    monkeypatch.setattr(algo_intake, "MAX_FILES", 1)
    with pytest.raises(ValueError, match="entries"):
        algo_intake.analyze(str(z))


def test_card_has_hash_flags_and_deduced_modality(tmp_path):
    from assistant.kb import algo_intake
    z = _zip(tmp_path / "a.zip", [("augment.py", "import numpy as np\nimport subprocess\n\ndef augment(X, y, n_new, seed):\n    return X[:n_new], None\n", 0)])
    info = algo_intake.analyze(str(z))
    assert len(info["archive_sha256"]) == 64 and info["modality"] == "ts" and any("subprocess" in f for f in info["code_flags"])
    assert algo_intake.deduce_modality({"py:augment.py": "def augment(data, n_new, seed):\n    return data"}) == "graph"
    assert algo_intake.deduce_modality({"py:augment.py": "import pandas as pd\ndef augment(df, label_col, n_new, seed): pass"}) == "tabular"


def test_environment_installs_binary_wheels_only(monkeypatch, tmp_path):
    from assistant.kb import user_env
    monkeypatch.setenv("AUGPILOT_USER_KB_DIR", str(tmp_path / "ukb"))
    (tmp_path / "algo").mkdir()
    (tmp_path / "algo" / "requirements.txt").write_text("tqdm\n", encoding="utf-8")
    cmds = user_env.commands("k", str(tmp_path / "algo"), sys.executable, docker=False)
    assert cmds[0][1:4] == ["-m", "venv", "--system-site-packages"]
    assert "--only-binary=:all:" in cmds[1] and not any(c[0] == "docker" for c in cmds)
    assert not user_env.ready("k", str(tmp_path / "algo"))


def _register(monkeypatch, tmp_path, code, mod="tabular", req=None):
    from assistant import tools
    kb = tmp_path / "kb"
    kb.mkdir()
    pd.DataFrame([dict(id="a", modality=mod, level="", dataset="iris0_min", algorithm="smote", seed=0, epochs=1, status="SUCCESS", time_s=1.0, fd_JS_mean=0.1)]
                 ).to_csv(kb / "benchmark.csv", index=False)
    monkeypatch.setenv("AUGPILOT_KB_DIR", str(kb))
    monkeypatch.setenv("AUGPILOT_USER_KB_DIR", str(tmp_path / "ukb"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "augment.py").write_text(code, encoding="utf-8")
    if req:
        (src / "requirements.txt").write_text(req, encoding="utf-8")
    ctx = tools.ToolContext()
    r = tools.dispatch(ctx, "register_algorithm", {"modality": mod, "path": str(src), "key": "mine"})
    assert tools.execute_pending(ctx, r["pending_id"], True)["status"] == "registered"
    return tools, ctx


def test_requirements_need_the_environment_first(monkeypatch, tmp_path):
    tools, ctx = _register(monkeypatch, tmp_path, GOOD, req="tqdm\n")
    with pytest.raises(ValueError, match="prepare_algorithm_env"):
        tools._validate_run({"modality": "tabular", "algorithms": ["mine"], "datasets": ["iris0_min"]})
    p = tools.dispatch(ctx, "prepare_algorithm_env", {"modality": "tabular", "algorithm": "mine"})
    assert p["status"] == "needs_confirmation" and "installs Python packages" in p["reason"] and p["plan"]["packages"] == ["tqdm"]
    cmd = ctx.pending[p["pending_id"]]["cmd"]
    assert cmd[1:3] == ["-m", "assistant.kb.user_env"] and "mine" in cmd


def test_benchmark_evaluation_needs_confirmation_and_uses_three_seeds(monkeypatch, tmp_path):
    tools, ctx = _register(monkeypatch, tmp_path, GOOD)
    r = tools.dispatch(ctx, "evaluate_user_algorithm", {"modality": "tabular", "algorithm": "mine", "datasets": ["iris0_min"]})
    assert r["status"] == "needs_confirmation" and r["plan"]["seeds"] == [0, 1, 2]
    cmd = tools._build_cmd(ctx.pending[r["pending_id"]]["args"])
    i = cmd.index("--seeds")
    assert cmd[i + 1:i + 4] == ["0", "1", "2"] and "--record" in cmd


def test_benchmark_evaluation_records_the_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("AUGPILOT_USER_KB_DIR", str(tmp_path / "ukb"))
    r, res = _tab(tmp_path, GOOD, ["--seeds", "0", "1", "--record", "--evaluation-dir", str(tmp_path / "ev")],
                  env=dict(os.environ, AUGPILOT_USER_KB_DIR=str(tmp_path / "ukb")))
    assert sorted(res["seed"]) == [0, 1] and set(res["status"]) == {"SUCCESS"}
    assert (tmp_path / "aug" / "seed1" / "mine" / "toy_augmented.csv").is_file()
    from assistant.kb import user_store
    runs = user_store.load_runs()
    assert {x["seed"] for x in runs} == {0, 1} and all(x["source"] == "user" for x in runs)


def test_user_algorithm_on_time_series(tmp_path):
    algo = tmp_path / "algo"
    algo.mkdir()
    (algo / "augment.py").write_text("import numpy as np\n\ndef augment(X, y, n_new, seed):\n"
                                     "    rng = np.random.default_rng(seed)\n    i = rng.integers(0, len(X), n_new)\n"
                                     "    return X[i] + 0.01, (None if y is None else y[i])\n", encoding="utf-8")
    dd = tmp_path / "data"
    dd.mkdir()
    np.savez(dd / "toyts.npz", data=np.random.rand(12, 16, 2).astype("float32"), labels=np.array([0] * 9 + [1] * 3))
    cmd = [sys.executable, str(ROOT / "run_user_algorithm.py"), "--modality", "ts", "--algorithm", "mine", "--algo-dir", str(algo),
           "--datasets", "toyts", "--datasets-dir", str(dd), "--augmented-dir", str(tmp_path / "aug"), "--results-dir", str(tmp_path / "res")]
    subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    res = pd.concat([pd.read_csv(f) for f in (tmp_path / "res").glob("runtime_*.csv")])
    assert res.iloc[0]["status"] == "SUCCESS", res.iloc[0]["error_message"]
    with np.load(tmp_path / "aug" / "toyts__mine.npz") as z:
        assert z["data"].shape == (12, 16, 2) and len(z["labels"]) == 12


def test_user_algorithm_on_graphs(tmp_path):
    torch = pytest.importorskip("torch")
    algo = tmp_path / "algo"
    algo.mkdir()
    (algo / "augment.py").write_text("def augment(data, n_new, seed):\n"
                                     "    tr = data['train_idx']\n    data['graphs'] = data['graphs'] + [data['graphs'][i] for i in tr[:n_new]]\n"
                                     "    return data\n", encoding="utf-8")
    dd = tmp_path / "data"
    dd.mkdir()
    g = lambda c: {"x": torch.rand(4, 3), "edge_index": torch.tensor([[0, 1, 2], [1, 2, 3]]), "y": c}
    torch.save({"kind": "graph", "graphs": [g(0)] * 8 + [g(1)] * 4, "n_orig": 12}, dd / "toyg.pt")
    cmd = [sys.executable, str(ROOT / "run_user_algorithm.py"), "--modality", "graph", "--algorithm", "mine", "--algo-dir", str(algo),
           "--datasets", "toyg", "--datasets-dir", str(dd), "--augmented-dir", str(tmp_path / "aug"), "--results-dir", str(tmp_path / "res")]
    subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    res = pd.concat([pd.read_csv(f) for f in (tmp_path / "res").glob("runtime_*.csv")])
    assert res.iloc[0]["status"] == "SUCCESS", res.iloc[0]["error_message"]
    out = torch.load(tmp_path / "aug" / "toyg__mine.pt", weights_only=False)
    assert len(out["graphs"]) > 12 and "train_idx" not in out
