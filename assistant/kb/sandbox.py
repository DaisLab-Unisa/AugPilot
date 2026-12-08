"""Runs code supplied by the user with limits, so that it cannot read the server's secrets or take the machine.

Two ways, chosen by `mode()`:
- docker: `docker run --network none --memory --cpus --read-only`, the algorithm and the data mounted read-only, the output
  in a separate folder. Used when Docker answers and the algorithm has its image (built by user_env.prepare).
- process: a child process on this computer, NOT sandboxed (the results say so). It gets only the environment variables
  it needs (no API keys), works in a temporary folder, and a watchdog stops it when it goes over the memory, CPU-time or
  wall-time limit. On Linux/macOS the limits are also set with setrlimit.
Both cap the size of the output and of the captured log.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

MEM_MB = 4096           # resident memory of the whole process tree
TIMEOUT_S = 900         # wall time
MAX_OUTPUT_MB = 512     # size of the result file
MAX_LOG = 20000         # characters of stdout/stderr kept
_KEEP = ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
         "LANG", "LC_ALL", "TZ", "CUDA_VISIBLE_DEVICES")


@dataclass
class Result:
    returncode: int
    stdout: str
    stderr: str
    killed: str = ""        # why the watchdog stopped it ("" = it ended on its own)
    sandbox: str = "none"   # docker | none
    peak_mb: float = 0.0    # highest resident memory of the process tree seen by the watchdog


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def mode(image: Optional[str]) -> str:
    return "docker" if image and docker_available() else "process"


def child_env(tmp: Path) -> Dict[str, str]:
    """Only what Python needs to start: no API keys, no tokens, home and temp inside the run's temporary folder."""
    env = {k: os.environ[k] for k in _KEEP if k in os.environ}
    for k in ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE"):
        env[k] = str(tmp)
    env.update(PYTHONNOUSERSITE="1", PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    return env


def docker_cmd(image: str, mounts: Dict[str, str], inner: List[str], mem_mb: int = MEM_MB, cpus: float = 2.0) -> List[str]:
    """mounts: host path -> container path; a container path ending with ':rw' is writable, the others are read-only."""
    cmd = ["docker", "run", "--rm", "--network", "none", "--memory", f"{mem_mb}m", "--memory-swap", f"{mem_mb}m",
           "--cpus", str(cpus), "--pids-limit", "256", "--read-only", "--tmpfs", "/tmp:rw,size=512m", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "-w", "/tmp"]
    for host, cont in mounts.items():
        rw = cont.endswith(":rw")
        cmd += ["-v", f"{Path(host).resolve()}:{cont[:-3] if rw else cont}:{'rw' if rw else 'ro'}"]
    return cmd + [image, *inner]


def _posix_limits(mem_mb: int, cpu_s: int, out_mb: int):
    def f():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2 ** 20 * 2, mem_mb * 2 ** 20 * 2))   # address space > RSS: margin
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (out_mb * 2 ** 20, out_mb * 2 ** 20))
    return f


def _tail(p: Path) -> str:
    try:
        b = p.read_bytes()
    except OSError:
        return ""
    t = b.decode("utf-8", "replace")
    return t if len(t) <= MAX_LOG else "[... cut ...]\n" + t[-MAX_LOG:]


def _kill(proc):
    try:
        import psutil
        p = psutil.Process(proc.pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except Exception:  # noqa: BLE001
        proc.kill()


def run(cmd: List[str], cwd: Path, env: Optional[Dict[str, str]] = None, timeout: int = TIMEOUT_S, mem_mb: int = MEM_MB,
        cpu_s: Optional[int] = None, out_mb: int = MAX_OUTPUT_MB, sandbox: str = "none") -> Result:
    """Runs cmd with a watchdog on wall time, CPU time and memory of the whole process tree."""
    cpu_s = cpu_s or timeout
    log = Path(tempfile.mkdtemp(prefix="augpilot_log_"))
    so, se = log / "out.txt", log / "err.txt"
    killed, peak = "", 0.0
    with open(so, "wb") as fo, open(se, "wb") as fe:
        kw = {}
        if os.name == "posix" and sandbox == "none":
            kw["preexec_fn"] = _posix_limits(mem_mb, cpu_s, out_mb)
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, **kw)
        try:
            import psutil
            ps = psutil.Process(proc.pid)
        except Exception:  # noqa: BLE001
            ps = None
        t0 = time.time()
        while proc.poll() is None:
            if time.time() - t0 > timeout:
                killed = f"time limit of {timeout} s exceeded"
            elif ps is not None and sandbox == "none":
                try:
                    tree = [ps, *ps.children(recursive=True)]
                    rss = sum(p.memory_info().rss for p in tree) / 2 ** 20
                    peak = max(peak, rss)
                    cpu = sum(sum(p.cpu_times()[:2]) for p in tree)
                    if rss > mem_mb:
                        killed = f"memory limit of {mem_mb} MB exceeded"
                    elif cpu > cpu_s:
                        killed = f"CPU time limit of {cpu_s} s exceeded"
                except Exception:  # noqa: BLE001  the process ended between two checks
                    pass
            if killed:
                _kill(proc)
                break
            time.sleep(0.2)
        proc.wait()
    r = Result(proc.returncode if not killed else -9, _tail(so), _tail(se), killed, sandbox, peak)
    shutil.rmtree(log, ignore_errors=True)
    return r


def check_output(path: Path, out_mb: int = MAX_OUTPUT_MB) -> None:
    if not path.is_file():
        raise RuntimeError("the algorithm wrote no output file")
    if path.stat().st_size > out_mb * 2 ** 20:
        raise RuntimeError(f"output larger than {out_mb} MB")
