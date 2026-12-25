"""Checkpoint stall on CPU: sync vs async, plan caching, writer cost, dedup balance (week 5).

  uv run torchrun --standalone --nproc-per-node=2 bench/ckpt_async.py \
      --config configs/tiny.yaml --out results/<run>/ckpt_async.json

For each mode it trains a few steps, then saves `--saves` times with one training step between
saves, and records what save() blocked for (delta) and, for async, how long until the save
was committed (time-to-durable). CPU-only: no pinned memory, no side stream; the GPU numbers
(and the nsys overlap trace) come from the week-7 runs. Numbers are for the machine they ran on.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.train.config import load_config
from phoenix.train.trainer import Trainer, exit_process, init_distributed, shutdown_distributed


def cpu_model() -> str:
    """The CPU, for results files (not the hostname, which can identify a person)."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def rss_kib(pid: int) -> dict[str, int]:
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("VmRSS", "RssAnon", "RssShmem"):
            out[k] = int(v.split()[0])
    return out


def run_mode(cfg, info, root: Path, mode: str, saves: int) -> dict:
    cfg = dataclasses.replace(cfg, ckpt=dataclasses.replace(cfg.ckpt, mode=mode, every=0, keep=2))
    tr = Trainer(cfg, info, ckpt_dir=root / mode)
    for _ in range(2):
        tr.train_step()
    blocking, snapshot, wait, durable, persist, commit = [], [], [], [], [], []
    step_ms = []
    for _ in range(saves):
        t0 = time.perf_counter()
        tr.train_step()
        step_ms.append((time.perf_counter() - t0) * 1e3)
        st = tr.save_checkpoint()
        blocking.append(st.blocking_ms)
        snapshot.append(st.snapshot_ms)
        wait.append(st.wait_ms)
        if mode == "sync":
            persist.append(st.persist_ms)
            commit.append(st.commit_ms)
    out: dict = {"mode": mode, "bytes_this_rank": st.bytes_written}
    if isinstance(tr.ckpt, AsyncCheckpointer):
        ck = tr.ckpt
        ck.wait()
        writer = ck._writer
        assert writer is not None
        out["writer_start_ms"] = writer.start_ms
        out["writer_rss_kib"] = rss_kib(writer.proc.pid)
        out["plan_ms_first"] = ck.plan_ms[0]
        out["plan_ms_cached_median"] = statistics.median(ck.plan_ms[1:])
        for r in ck.take_finished():
            durable.append(r["durable_ms"])
            persist.append(r["persist_ms"])
            commit.append(r["commit_ms"])
    tr.close()

    def summary(xs: list[float]) -> dict | None:
        if not xs:
            return None
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)}

    out.update(
        blocking_ms=summary(blocking),
        blocking_ms_first=blocking[0],
        blocking_ms_steady=summary(blocking[1:]),
        snapshot_ms=summary(snapshot),
        wait_ms=summary(wait),
        persist_ms=summary(persist),
        commit_ms=summary(commit),
        durable_ms=summary(durable),
        train_step_ms=summary(step_ms),
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--saves", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None, help="checkpoint dir (default: a temp dir)")
    args = ap.parse_args()
    info = init_distributed(timeout_s=600)
    cfg = load_config(args.config)
    box = [args.root or (tempfile.mkdtemp(prefix="phoenix-bench-") if info.rank == 0 else None)]
    dist.broadcast_object_list(box, src=0)
    root = Path(box[0])

    results = {}
    for mode in ("sync", "async"):
        results[mode] = run_mode(cfg, info, root, mode, args.saves)
    # dedup balance: bytes each rank writes, rank-0-writes-replicas vs worst-fit
    for dedup in ("rank0", "balanced"):
        c = dataclasses.replace(cfg, ckpt=dataclasses.replace(cfg.ckpt, dedup=dedup, mode="sync"))
        tr = Trainer(c, info, ckpt_dir=root / f"dedup-{dedup}")
        tr.train_step()
        results[f"dedup_{dedup}_bytes_this_rank"] = tr.save_checkpoint().bytes_written
        tr.close()

    gathered: list = [None] * info.world_size
    dist.all_gather_object(gathered, results)
    if info.rank == 0:
        report = {
            "cpu": cpu_model(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "world_size": info.world_size,
            "config": cfg.name,
            "saves": args.saves,
            "ckpt_dir": str(root),
            "per_rank": gathered,
        }
        text = json.dumps(report, indent=1)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n")
        r0 = gathered[0]
        for mode in ("sync", "async"):
            m = r0[mode]
            print(
                f"{mode:5s} blocking first {m['blocking_ms_first']:.1f} ms, steady median "
                f"{m['blocking_ms_steady']['median']:.1f} ms; persist median "
                f"{m['persist_ms']['median']:.1f} ms"
                + (
                    f"; durable median {m['durable_ms']['median']:.1f} ms"
                    if m["durable_ms"]
                    else ""
                )
            )
        a = r0["async"]
        print(
            f"plan first {a['plan_ms_first']:.2f} ms, cached {a['plan_ms_cached_median']:.3f} ms;"
            f" writer start {a['writer_start_ms']:.0f} ms, RSS {a['writer_rss_kib']}"
        )
        for d in ("rank0", "balanced"):
            print(
                f"dedup {d}: bytes per rank {[g[f'dedup_{d}_bytes_this_rank'] for g in gathered]}"
            )
    shutdown_distributed()


if __name__ == "__main__":
    main()
    exit_process(0)
