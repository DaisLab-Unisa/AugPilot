"""ts and graph runs use the interpreter of their own environment (it has torch for the metrics), not the one running the interface."""
import config
from assistant import tools


def _cmd(modality):
    return tools._build_cmd(dict(modality=modality, algorithms=["a"], datasets=["d"], epochs=1, device="cpu", n_samples=None))


def test_assistant_uses_the_modality_environment(monkeypatch):
    import web_ui.app as W
    monkeypatch.setattr(config, "get_env_python", lambda name: f"/envs/{name}/python")
    for mod in ("ts", "graph"):
        assert _cmd(mod)[0] == f"/envs/{mod}/python" and _cmd(mod)[1].endswith("run_modality.py")
        assert W._modality_python(mod) == f"/envs/{mod}/python"


def test_falls_back_to_the_running_interpreter(monkeypatch):
    import sys
    monkeypatch.setattr(config, "get_env_python", lambda name: sys.executable)
    assert tools.modality_python("ts") == sys.executable
