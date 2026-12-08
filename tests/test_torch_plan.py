"""scripts/torch_plan.py: PyTorch build chosen from the GPU, the driver and the environment (no network, no GPU needed)."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("torch_plan", Path(__file__).resolve().parent.parent / "scripts" / "torch_plan.py")
tp = importlib.util.module_from_spec(spec)
sys.modules["torch_plan"] = tp
spec.loader.exec_module(tp)


def machine(gpu=True, cc="8.9", drv_cuda="13.5"):
    return {"gpu": gpu, "name": "x" if gpu else None, "compute_capability": cc if gpu else None, "driver": "1", "driver_cuda": drv_cuda if gpu else None, "toolkit": None}


def plan(env, **kw):
    return tp.plan_for(env, machine(**kw), online=False)


def test_no_gpu_gives_cpu_build():
    p = plan("tabular", gpu=False)
    assert p["tag"] == "cpu" and p["torch"] == "2.6.0+cpu" and not p["gpu"]


def test_ada_gpu_keeps_the_tested_build():
    p = plan("graph")
    assert p["torch"] == "2.6.0+cu124" and p["tested"] and p["find_links"].endswith("torch-2.6.0+cu124.html")
    assert plan("argn")["torch"] == "2.9.1+cu126"


def test_old_driver_lowers_the_cuda_version():
    assert plan("ts", drv_cuda="12.4")["tag"] == "cu124"
    assert plan("ts", drv_cuda="11.8")["tag"] == "cu118"


def test_blackwell_needs_a_newer_torch():
    p = plan("tabular", cc="12.0")
    assert p["tag"] in ("cu128",) and p["torch"].startswith("2.7.1") and not p["tested"] and "not tested" in p["note"]


def test_blackwell_with_argn_which_has_no_fallback_keeps_cuda_12_8_or_more():
    assert plan("argn", cc="12.0")["tag"] in ("cu128", "cu130")


def test_driver_too_old_for_any_build_gives_cpu():
    assert plan("tabular", drv_cuda="11.0")["tag"] == "cpu"


def test_rewrite_lock_changes_torch_and_pyg_tags_only():
    lock = "numpy==1.26.4\ntorch==2.6.0+cu124\ntorchvision==0.21.0+cu124\ntorch_scatter==2.1.2+pt26cu124\ntorch-geometric==2.8.1\n"
    out = tp.rewrite_lock(lock, plan("graph", drv_cuda="12.6", cc="8.9") | {"tag": "cpu", "torch": "2.6.0+cpu", "torchvision": "0.21.0+cpu", "torchaudio": "2.6.0+cpu", "pyg_tag": "pt26cpu"})
    assert out.splitlines() == ["numpy==1.26.4", "torch==2.6.0+cpu", "torchvision==0.21.0+cpu", "torch_scatter==2.1.2+pt26cpu", "torch-geometric==2.8.1"]


def test_rewrite_lock_adds_the_suffix_to_a_plain_pin():
    out = tp.rewrite_lock("torch==2.9.1\ntorchaudio==2.9.1\n", plan("argn"))
    assert out.splitlines() == ["torch==2.9.1+cu126", "torchaudio==2.9.1+cu126"]
