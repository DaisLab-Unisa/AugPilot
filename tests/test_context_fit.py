"""Assistant history fitted to the context window (Ollama silently cuts the prompt) and more tolerant tools."""
import json

from assistant.agent import fit_context
from assistant import tools, recommender


def _turn(i, size):
    return [{"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "list_algorithms", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "x" * size}]},
            {"role": "assistant", "content": [{"type": "text", "text": f"answer {i}"}]}]


def _chars(ms):
    return sum(len(m["content"]) if isinstance(m["content"], str) else len(json.dumps(m["content"])) for m in ms)


def test_nothing_to_do_within_budget():
    ms = _turn(0, 100) + [{"role": "user", "content": "now"}]
    assert fit_context(ms, 10_000, 4) == 0 and len(ms) == 5


def test_old_results_shortened_before_dropping_turns():
    ms = _turn(0, 8000) + _turn(1, 8000) + [{"role": "user", "content": "now"}]
    n = fit_context(ms, 3000, 8)
    assert n > 0 and ms[-1]["content"] == "now"
    assert _chars(ms) <= 3000


def test_oldest_turns_dropped_and_current_turn_kept():
    ms = []
    for i in range(6):
        ms += _turn(i, 2000)
    cur = len(ms)
    ms.append({"role": "user", "content": "current question"})
    ms.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "z", "content": "y" * 5000}]})
    fit_context(ms, 4000, cur)
    assert ms[0]["role"] == "user" and isinstance(ms[0]["content"], str)      # the history restarts from the start of a turn
    assert any(m["content"] == "current question" for m in ms)
    assert any(isinstance(m["content"], list) and m["content"][0].get("content") == "y" * 5000 for m in ms)   # current result whole


def test_recommend_ignores_unknown_and_null_arguments():
    r = tools._recommend(None, {"modality": "tabular", "contains": "smote", "time_budget_s": None, "top_k": 2, "executable_only": True})
    assert "error" not in r


def test_unknown_tool_lists_available_ones():
    r = tools.dispatch(None, "list_results", {})
    assert "list_algorithms" in r["error"]


def test_missing_modality_is_inferred_and_unavailable_env_is_never_recommended(monkeypatch):
    assert tools._infer_modality({"dataset": "cora"}) in ("graph", "tabular")
    assert tools._infer_modality({}) == "tabular"
    monkeypatch.setattr(recommender, "_env_ok", lambda k: not k.startswith("gx-"))
    r = recommender.recommend("tabular", top_k=300)
    ranked = {x["algorithm"] for x in r.get("ranking", r.get("recommendations", []))}
    assert not any(k.startswith("gx-") for k in ranked)


def test_status_resolves_miscopied_ids_and_explains_pending_ids():
    import threading

    class T:
        logs: list = []
        _lock = threading.Lock()

        def to_dict(self):
            return {"status": "SUCCESS"}

    class TM:
        tasks = {"8826f081": T(), "34dcb700": T()}

        def get_task(self, i):
            return self.tasks.get(i)

    class Ctx:
        task_manager = TM()
        pending = {"de68e244": {}}

    r = tools._status(Ctx(), {"task_id": "8826f1"})          # missing digits
    assert r.get("finished") and "assumed 8826f081" in r["note"]
    assert "34dcb700" in tools._status(Ctx(), {"task_id": "34d2"}).get("note", "")      # start of the id
    r = tools._status(Ctx(), {"task_id": "de68e244"})
    assert "pending_id" in r["error"] and "known_tasks" in r
    assert "known_tasks" in tools._status(Ctx(), {"task_id": "ffffffff"})
    assert "assumed 8826f081" in tools._status(Ctx(), {"task_id": "8826f?"}).get("note", "")      # placeholder in place of the last digits
    r = tools._status(Ctx(), {"task_id": "<pending>"})
    assert "error" in r and r["known_tasks"][0]["task_id"] == "8826f081"


def test_unknown_algorithm_error_gives_hints():
    from assistant import catalog
    try:
        catalog.find("tabular", "smote-x")
    except KeyError as e:
        assert "similar names" in str(e) or "another modality" in str(e)


def test_missing_required_argument_is_explained():
    r = tools.dispatch(None, "evaluate", {"algorithms": ["jitter"], "modality": "ts"})
    assert "missing required" in r["error"] and "dataset" in r["error"]


def test_dataset_of_another_modality_is_pointed_out():
    from assistant import datasets_tools
    import pytest
    try:
        datasets_tools.resolve_dataset("tabular", "cora")
    except FileNotFoundError as e:
        assert "graph" in str(e) or "list_datasets" in str(e)
    else:
        pytest.skip("cora is also tabular")


def test_modality_inferred_from_algorithm_when_no_dataset():
    from assistant import catalog, config
    for mod in config.MODALITIES:
        if mod == "tabular":
            continue
        k = catalog.get_catalog(mod)["algorithms"][0]["key"]
        if k not in {a["key"] for a in catalog.get_catalog("tabular")["algorithms"]}:
            assert tools._infer_modality({"algorithm": k}) == mod


def test_invented_dataset_path_falls_back_to_name():
    from assistant import datasets_tools
    import pytest
    real = datasets_tools.resolve_dataset("tabular", "yeast1")
    assert datasets_tools.resolve_dataset("tabular", "datasets_user/yeast1.csv") == real
    assert datasets_tools.resolve_dataset("tabular", "/data/yeast1.csv") == real
    with pytest.raises(FileNotFoundError):
        datasets_tools.resolve_dataset("tabular", "datasets_user/does_not_exist_xyz.csv")
