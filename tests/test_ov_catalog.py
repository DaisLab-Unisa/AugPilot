"""The extra oversamplers `ov-*` (T1 of PIANO_ESPANSIONE.md): catalog and worker must agree."""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _runner_keys() -> set:
    tree = ast.parse((ROOT / "workers" / "run_os_extra_worker.py").read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNNERS":
            return {k.value for k in n.value.keys}
    raise AssertionError("RUNNERS not found")


def test_ov_catalog_matches_worker_and_has_provenance():
    doc = json.loads((ROOT / "catalog_info" / "os_extra_classes.json").read_text(encoding="utf-8"))
    keys = {a["key"] for a in doc["algorithms"]}
    assert keys == _runner_keys() and doc["count"] == len(keys) == 12
    for a in doc["algorithms"]:
        assert a["key"].startswith("ov-") and a["license"] and a["source"] and a["reference"]["title"], a["key"]
    assert "ov-borderline-simplicial-smote" not in keys  # NO-GO of the probe: defect in third-party code


def test_ov_keys_reach_the_dispatcher_and_the_job():
    import algorithms_runner as ar
    import config
    assert set(config.OVERSAMPLER_EXTRA_ALGORITHMS) <= set(ar.ALGORITHM_HANDLERS)
    assert not set(config.OVERSAMPLER_EXTRA_ALGORITHMS) & set(config.SMOTE_VARIANTS_ALGORITHMS)
    src = (ROOT / "bench" / "run_tab_job.py").read_text(encoding="utf-8")
    assert 'algo.startswith(("sv-", "ov-"))' in src  # two-class input like the sv-* ones
