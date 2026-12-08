"""The extra generative models `gx-*` (T2 of PIANO_ESPANSIONE.md): catalog and worker must agree."""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _runner_keys() -> set:
    tree = ast.parse((ROOT / "workers" / "run_gen_extra_worker.py").read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNNERS":
            return {k.value for k in n.value.keys}
    raise AssertionError("RUNNERS not found")


def test_gx_catalog_matches_worker_and_has_provenance():
    doc = json.loads((ROOT / "catalog_info" / "gen_extra_classes.json").read_text(encoding="utf-8"))
    keys = {a["key"] for a in doc["algorithms"]}
    assert keys == _runner_keys() and doc["count"] == len(keys) == 7
    for a in doc["algorithms"]:
        assert a["key"].startswith("gx-") and a["license"] and a["source"] and a["reference"]["title"], a["key"]
    assert not any("rtvae" in k or "decaf" in k for k in keys)  # NO-GO of the probe: degenerate output or too slow


def test_gx_keys_reach_the_dispatcher_and_the_job():
    import algorithms_runner as ar
    import config
    assert set(config.GENERATIVE_EXTRA_ALGORITHMS) <= set(ar.ALGORITHM_HANDLERS)
    assert not set(config.GENERATIVE_EXTRA_ALGORITHMS) & (set(config.SMOTE_VARIANTS_ALGORITHMS)
                                                          | set(config.OVERSAMPLER_EXTRA_ALGORITHMS))
    src = (ROOT / "bench" / "run_tab_job.py").read_text(encoding="utf-8")
    assert '"gx-tabfairgdt"' in src and "generative-extra" in src
    assert ar.GX_SYNTHCITY <= set(config.GENERATIVE_EXTRA_ALGORITHMS)  # the synthcity methods use envs/gen_extra
