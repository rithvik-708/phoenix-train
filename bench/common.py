"""Shared helpers for the week-7 benchmarks (E1-E5): environment pinning, a host-memory sampler
that runs in its own process, derived configs, and incremental JSON results.

Results never record the hostname: the CPU/GPU model, driver, CUDA and torch versions are what
make a number reproducible, and a hostname can identify a person.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _meminfo() -> dict[str, int]:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, v = line.partition(":")
        out[k] = int(v.split()[0])  # KiB
    return out


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def env_info() -> dict[str, Any]:
    """What a number depends on (SPEC §5: GPU SKU, driver, CUDA, torch, disk, fio)."""
    import torch

    mi = _meminfo()
    shm = os.statvfs("/dev/shm") if os.path.isdir("/dev/shm") else None
    info: dict[str, Any] = {
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gib": round(mi["MemTotal"] / 2**20, 1),
        "dev_shm_gib": round(shm.f_blocks * shm.f_frsize / 2**30, 1) if shm else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "git": _run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]),
    }
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
        info["driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    env_file = os.environ.get("PHOENIX_BENCH_ENV")  # written by scripts/gpu_env.sh (fio, disk)
    if env_file and Path(env_file).exists():
        info["machine"] = json.loads(Path(env_file).read_text())
    return info


def fio_gbps() -> float | None:
    m = env_info().get("machine") or {}
    v = m.get("fio_seq_write_gbps")
    return float(v) if v else None


SAMPLER = r"""
import os, sys, time
out, interval = sys.argv[1], float(sys.argv[2])
parent = os.getppid()
with open(out, "w", buffering=1) as f:
    while os.getppid() == parent:  # exit with the process that started us, however it ended
        mi = {}
        for line in open("/proc/meminfo"):
            k, _, v = line.partition(":")
            if k in ("MemTotal", "MemAvailable"):
                mi[k] = int(v.split()[0])
        f.write(f"{time.time():.3f} {mi['MemTotal'] - mi['MemAvailable']}\n")
        time.sleep(interval)
"""


class MemSampler:
    """Node-wide used host memory (MemTotal - MemAvailable: counts /dev/shm staging, pinned
    buffers and every process; reclaimable page cache excluded) sampled by a separate process,
    so sampling takes no GIL time from training. Call peak_kib(t0, t1) after stop()."""

    def __init__(self, path: Path, interval_s: float = 0.05):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", SAMPLER, str(path), str(interval_s)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.2)

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait()

    def samples(self) -> list[tuple[float, int]]:
        out = []
        for line in self.path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                out.append((float(parts[0]), int(parts[1])))
        return out

    def used_kib(self, t0: float, t1: float) -> list[int]:
        return [u for t, u in self.samples() if t0 <= t <= t1]


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def derive_config(base: str | Path, out: str | Path, **sections: dict[str, Any]) -> str:
    """Write base YAML with sections overridden (e.g. data={"path": ...}, ckpt={...})."""
    raw = yaml.safe_load(Path(base).read_text())
    raw = merge(raw, sections)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(raw, sort_keys=False))
    return str(out)


def summary(xs: list[float]) -> dict[str, float] | None:
    if not xs:
        return None
    return {
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
        "n": len(xs),
    }


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, p)
