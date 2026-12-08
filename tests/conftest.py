import pytest


@pytest.fixture(autouse=True)
def _backend_claude_di_default(monkeypatch):
    """The tests must not use the real Ollama cloud (keys in ChaviOllama.json): backend fixed to claude."""
    monkeypatch.setenv("ASSISTANT_BACKEND", "claude")


@pytest.fixture(autouse=True)
def _kb_assente_di_default(monkeypatch, tmp_path_factory):
    """The historical recommender tests (real CSVs) must not depend on the real KB in assistant/kb/: non-existent folder.
    The KB tests (test_recommender_kb.py) build a fake KB and point to it with kb_dir or AUGPILOT_KB_DIR."""
    monkeypatch.setenv("AUGPILOT_KB_DIR", str(tmp_path_factory.getbasetemp() / "no_kb"))


@pytest.fixture(autouse=True)
def _strato_utente_isolato(monkeypatch, tmp_path_factory):
    """Datasets and algorithms confirmed by the user (kb_user/) must not leak out of the tests nor depend on the real disk."""
    monkeypatch.setenv("AUGPILOT_USER_KB_DIR", str(tmp_path_factory.mktemp("kb_user")))


@pytest.fixture(autouse=True)
def _installazione_completa_di_default(monkeypatch, request):
    """The tests have neither envs/ nor Algorithms/: without this, every run would be refused. test_install_check.py uses the real check."""
    if request.module.__name__.endswith("test_install_check"):
        return
    from assistant import install_check
    monkeypatch.setattr(install_check, "missing", lambda modality, key: [])


# Tests that read the full datasets and the historical CSVs of the benchmark (folders datasets/, datasets_graph/,
# evaluation_metrics/, not redistributed): in a clean clone they are skipped with an explicit reason.
_NEED_FULL_DATA = {
    "test_recommend_tabular_real_data", "test_recommend_fairness_filter",
    "test_recommend_time_budget_and_unmeasured_warning", "test_compare_and_explain_tabular_real",
    "test_analyze_tabular", "test_analyze_ts_and_graph", "test_list_datasets",
    "test_agent_loop_tool_use_and_result_pairing", "test_run_requires_confirmation[kw2]",
    "test_bp_offline_chat_declares_offline_and_tools_still_work", "test_fallback_without_kb",
    "test_run_modality_dall_endpoint_usa_cartelle_dedicate", "test_invented_dataset_path_falls_back_to_name",
}


def pytest_collection_modifyitems(config, items):
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if all((root / p).exists() for p in ("datasets/adult_min.csv", "datasets_graph/cora.pt", "evaluation_metrics")):
        return
    skip = pytest.mark.skip(reason="needs the full benchmark datasets and historical CSVs (not redistributed, see README)")
    for it in items:
        if it.name in _NEED_FULL_DATA:
            it.add_marker(skip)
