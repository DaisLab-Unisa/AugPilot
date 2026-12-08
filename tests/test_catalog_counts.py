"""The catalog counts (UI and assistant) must match the paper and the real final KB.

Paper: 210 algorithms = 122 tabular (17 + 86 smote_variants oversamplers + 12 extra oversamplers `ov-*` + 7 extra generative `gx-*`) + 43 time series (39 + 4 `tsaug-*`) + 45 graphs (41 + 4 rewiring);
all executable (122 + 43 + 45). Removed from the catalog on 25-11 (user decisions): 4 oversamplers with the majority of runs FAILED (sv-spy, sv-isomap-hybrid, sv-e-smote, sv-smmo) and the 9 described-only ones (octree, harmonic, synthetic-llm, rgan, timegan-orig, nl_dropedge_repo, nl_gaug_orig, nl_graphmix, nl_nodeaug).
Executable = at least one SUCCESS/FALLBACK run in the KB (assistant/kb/benchmark.csv).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant import catalog  # noqa: E402
from assistant.kb import store  # noqa: E402

SV_DESCRIBED: set = set()  # no described oversampler: the 4 without successful runs were removed
TOTAL = {"tabular": 122, "ts": 43, "graph": 45}
EXECUTABLE = {"tabular": 122, "ts": 43, "graph": 45}


@pytest.fixture(autouse=True)
def _kb_reale(monkeypatch):
    monkeypatch.setenv("AUGPILOT_KB_DIR", str(store.DEFAULT_DIR))


def test_assistant_catalog_counts_match_paper():
    exe = 0
    for mod, n in TOTAL.items():
        algos = catalog.get_catalog(mod)["algorithms"]
        assert len(algos) == n, mod
        assert len({a["key"] for a in algos}) == n, mod
        got = sum(a["status"] == "executable" for a in algos)
        assert got == EXECUTABLE[mod], (mod, got)
        assert all(a["status"] in ("executable", "described") for a in algos), mod
        exe += got
    assert sum(TOTAL.values()) == 210 and exe == 210


def test_tabular_catalog_is_core_algorithms_and_follows_kb():
    import config as root_config
    algos = {a["key"]: a for a in catalog.get_catalog("tabular")["algorithms"]}
    assert set(algos) == (set(root_config.CORE_ALGORITHMS) | set(root_config.SMOTE_VARIANTS_ALGORITHMS)
                          | set(root_config.OVERSAMPLER_EXTRA_ALGORITHMS) | set(root_config.GENERATIVE_EXTRA_ALGORITHMS))
    assert len(root_config.SMOTE_VARIANTS_ALGORITHMS) == 86 and "sv-smote" not in algos
    assert len(root_config.OVERSAMPLER_EXTRA_ALGORITHMS) == 12 and all(k.startswith("ov-") for k in root_config.OVERSAMPLER_EXTRA_ALGORITHMS)
    assert len(root_config.GENERATIVE_EXTRA_ALGORITHMS) == 7 and all(k.startswith("gx-") for k in root_config.GENERATIVE_EXTRA_ALGORITHMS)
    assert algos["goggle"]["status"] == "executable" and algos["kamino"]["status"] == "executable"
    assert all(a["status"] == "executable" for a in algos.values())
    for mod in TOTAL:
        done = store.completed_algos(mod)
        for a in catalog.get_catalog(mod)["algorithms"]:
            assert (a["status"] == "executable") == (store.canon_algo(a["key"]) in done), (mod, a["key"])


def test_ui_api_modalities_match_paper():
    from web_ui import app as webapp
    client = webapp.app.test_client()
    mods = {m["id"]: m for m in client.get("/api/modalities").get_json()}
    for mod, n in TOTAL.items():
        c = mods[mod]["counts"]
        assert c["total"] == n and c["executable"] == EXECUTABLE[mod], (mod, c)
        assert c["wired"] == 0 and c["described"] == n - EXECUTABLE[mod], (mod, c)
    assert sum(m["counts"]["executable"] for m in mods.values()) == 210


def test_ui_tabular_runnable_only_when_executable_and_described_refused():
    from web_ui import app as webapp
    client = webapp.app.test_client()
    algos = client.get("/api/modality/tabular/algorithms").get_json()["algorithms"]
    assert len(algos) == 122 and "sydc" not in {a["key"] for a in algos}
    for a in algos:
        assert a["runnable"] == (a["status"] == "executable")
    listed = {a["id"] for a in client.get("/api/algorithms").get_json()}
    assert listed == {a["key"] for a in algos if a["runnable"]} and len(listed) == 122
    r = client.post("/api/run_augmentation", json={"algorithms": ["octree"], "datasets": ["iris0_min"]})
    assert r.status_code == 400  # octree is no longer in the catalog (removed on 25-11)


def test_results_all_include_kb_rows(_kb_reale):
    """The Catalog cards count the runs of the knowledge base (file 'benchmark_kb')."""
    from web_ui.app import app
    c = app.test_client()
    for mod, n_algos in (("tabular", 122), ("ts", 43), ("graph", 45)):
        resp = c.get(f"/api/modality/{mod}/results?all=1")
        assert b"NaN" not in resp.data, mod  # NaN is not valid JSON: the browser would reject the response
        recs = resp.get_json()["records"]
        kb = [r for r in recs if r.get("file") == "benchmark_kb"]
        assert kb, mod
        assert len({r["algorithm"] for r in kb if str(r["status"]).upper() in ("SUCCESS", "FALLBACK")}) == n_algos


def test_described_only_matches_kb_and_is_excluded_from_all():
    """`config.DESCRIBED_ONLY` (skipped by `main.py --algorithms all`) = the tabular algorithms with no run in the final KB."""
    import ast
    cfg = ast.parse((ROOT / "config.py").read_text(encoding="utf-8"))
    consts = {t.id: ast.literal_eval(n.value) for n in cfg.body if isinstance(n, ast.Assign)
              for t in n.targets if getattr(t, "id", None) in ("CORE_ALGORITHMS", "DESCRIBED_ONLY")}
    described = {a["key"] for a in catalog.get_catalog("tabular")["algorithms"] if a["status"] == "described"}
    assert set(consts["DESCRIBED_ONLY"]) | SV_DESCRIBED == described
    assert set(consts["DESCRIBED_ONLY"]) == set()  # the three substitutes (octree, harmonic, synthetic-llm) were removed
    assert set(consts["DESCRIBED_ONLY"]) <= set(consts["CORE_ALGORITHMS"])
    src = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "a not in DESCRIBED_ONLY" in src  # 'all' expands to the runnable algorithms only
