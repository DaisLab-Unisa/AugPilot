"""Additional benchmark modalities: time series (ts) and graphs (graph).

Common contract (applies to every algorithm of every modality):
- each algorithm has a worker `modalities/<mod>/workers/<key>.py` launched as a subprocess
  with the python of the indicated environment (envs/<env>/Scripts/python.exe, otherwise the current one);
- arguments: --data <path or dataset name> --out <output file> --n_samples N --epochs E
  --device cpu|cuda --seed S [--label_col ...];
- the LAST stdout line is a JSON: {"status": "SUCCESS"|"FAILED", "time_s": float,
  "peak_mem_mb": float, "n_generated": int, "error_message": str};
- a failure must stay a failure: never silently fall back to another method.
"""
from .base import AlgoSpec, REGISTRY, register, get_spec, list_specs, run_algorithm  # noqa: F401
