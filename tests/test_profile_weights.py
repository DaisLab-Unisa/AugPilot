"""Profile weights: the documented table is generated from the code, and a failed run is zero only on the dimensions a dataset has."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from assistant.kb import scoring

ROOT = Path(__file__).resolve().parent.parent


def test_failed_run_is_zero_only_on_dimensions_the_dataset_has():
    rows = [dict(id=f"{a}{s}", modality="ts", level="", dataset="d", algorithm=a, seed=s, epochs=1, status=st, time_s=1.0 + i,
                 m_ED=0.1 * (i + 1), m_PS=0.5 + 0.1 * i, _ds="d", _algo=a)
            for s in (0, 1) for i, (a, st) in enumerate((("a", "SUCCESS"), ("b", "SUCCESS"), ("c", "FAILED")))]
    out = scoring.score_dataset(pd.DataFrame(rows), "ts")
    assert out["c"]["axis_scores"]["fidelity"] == 0.0 and out["c"]["axis_scores"]["utility"] == 0.0 and out["c"]["axis_scores"]["speed"] == 0.0
    for ax in ("diversity", "privacy"):                                  # no metric exists for them: absent, not zero
        assert all(v["axis_scores"][ax] is None for v in out.values())


@pytest.mark.skipif(not (ROOT / "assistant" / "kb" / "benchmark.csv").is_file(), reason="benchmark knowledge base not present")
def test_profile_weights_doc_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_profile_weights.py"), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
