"""Common seed for the workers: if the environment variable AUG_SEED is set
(by the benchmark job, bench/run_tab_job.py), it fixes random, numpy and torch.
Without AUG_SEED it does nothing, so the historical behaviour is unchanged."""
import os
import random


def apply_env_seed() -> None:
    raw = os.environ.get("AUG_SEED")
    if raw is None or raw == "":
        return
    seed = int(raw)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
