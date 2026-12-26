"""E1 (checkpoint stall vs. baselines) and E2 (ablation ladder), SPEC §5.

  torchrun --standalone --nproc-per-node=4 bench/e1_stall.py --config <cfg> --suite e1 \
      --out results/<env>/<run>/e1_<model>.json

One model is built once; each method gets a fresh checkpointer and its own directory. Per
method: `--baseline-steps` steps with nothing in flight (the reference step time), then
`--saves` saves. After each save, training continues while the save is in flight (async) until
it is durable, then `--gap` more steps. Recorded per method (rank 0's view; δ is the max over
ranks for each save):

  blocking_ms   δ: what save() blocked the training loop for
  durable_ms    save() call -> committed on disk (sync: = δ)
  dip           mean step time while a save was in flight / reference step time - 1
  peak_ram_gib  node-wide used host memory, peak during the method's saves minus just before
                them (staging buffers, pinned memory, writer and DCP processes; all ranks)
  ckpt_bytes    bytes of one committed checkpoint on disk; gbps = ckpt_bytes / durable
  pct_fio       gbps as a share of the fio sequential-write bandwidth, if measured

The first save of a method pays one-time costs (writer start, staging allocation, pinning,
DCP planning); `first` and `steady` (saves 2..n) are reported separately. Results are written
after every method, so a crash keeps what finished.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from common import MemSampler, env_info, fio_gbps, summary, write_json
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

from phoenix.ckpt import format as fmt
from phoenix.ckpt.dcp_ckpt import dir_bytes
from phoenix.fsutil import fsync_dir
from phoenix.train.config import SYNC_MODES, Config, load_config
from phoenix.train.trainer import (
    Trainer,
    exit_process,
    init_distributed,
    make_checkpointer,
    nvtx,
    shutdown_distributed,
)

E1: dict[str, dict[str, Any] | None] = {
    "torch_save": None,  # gather the full state on rank 0, torch.save it
    "dcp": {"mode": "dcp"},
    "dcp_async": {"mode": "dcp_async"},
    "dcp_async_proc": {"mode": "dcp_async_proc"},
    "phoenix_no_plan_cache": {"mode": "async", "plan_cache": False},
    "phoenix": {"mode": "async"},
}
# E2: one switch at a time. The writer process comes before pinning and the side stream
# (SPEC lists it after): pinned staging only pays off once the copy is decoupled from the
# write, and this order turns on exactly one switch per rung. DESIGN.md §6 records it.
_OFF = {"pin": False, "side_stream": False, "plan_cache": False, "dedup": "rank0"}
E2: dict[str, dict[str, Any] | None] = {
    "0_sync": {"mode": "sync", "dedup": "rank0"},
    "1_writer_process": {"mode": "async", **_OFF},
    "2_pinned": {"mode": "async", **_OFF, "pin": True},
    "3_side_stream": {"mode": "async", **_OFF, "pin": True, "side_stream": True},
    "4_plan_cache": {"mode": "async", "dedup": "rank0"},
    "5_dedup_balance": {"mode": "async"},
}
SUITES = {"e1": E1, "e2": E2}


def sync_device(tr: Trainer) -> None:
    if tr.info.device.type == "cuda":
        torch.cuda.synchronize()


def any_rank(tr: Trainer, flag: bool) -> bool:
    t = torch.tensor([1.0 if flag else 0.0], device=tr.info.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def timed_step(tr: Trainer) -> float:
    t0 = time.perf_counter()
    tr.train_step()
    sync_device(tr)
    return (time.perf_counter() - t0) * 1e3


def torch_save(tr: Trainer, d: Path) -> tuple[float, int]:
    """The naive baseline: all-gather the full state dict to CPU, rank 0 writes one file."""
    t0 = time.perf_counter()
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    msd, osd = get_state_dict(tr.model, tr.opt, options=opts)
    nbytes = 0
    if tr.info.rank == 0:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "ckpt.pt.tmp"
        with open(tmp, "wb") as f:
            torch.save({"model": msd, "optim": osd, "step": tr.step}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, d / "ckpt.pt")
        fsync_dir(d)
        nbytes = (d / "ckpt.pt").stat().st_size
    del msd, osd
    dist.barrier()
    return (time.perf_counter() - t0) * 1e3, nbytes


def run_method(
    tr: Trainer, base: Config, name: str, over: dict[str, Any] | None, root: Path, args: Any
) -> dict[str, Any]:
    d = root / name
    ck = None
    if over is not None:
        ckpt = dataclasses.replace(base.ckpt, every=0, keep=1, **over)
        cfg = dataclasses.replace(base, ckpt=ckpt)
        ck = make_checkpointer(cfg, tr.info, d)
        tr.cfg, tr.ckpt = cfg, ck
    ref = [timed_step(tr) for _ in range(args.baseline_steps)]
    blocking, durable, during, nbytes = [], [], [], 0
    t_start = time.time()
    for _ in range(args.saves):
        sync_device(tr)
        with nvtx(f"bench/{name}"):
            if ck is None:
                ms, nbytes = torch_save(tr, d)
                blocking.append(ms)
                durable.append(ms)
            else:
                st = tr.save_checkpoint()
                blocking.append(st.blocking_ms)
                if tr.cfg.ckpt.mode not in SYNC_MODES:
                    # Train while any rank's save is in flight. The ranks decide together:
                    # one rank stepping alone would pair its collectives with the wrong ones.
                    for _ in range(args.max_inflight_steps):
                        ck.poll()
                        if not any_rank(tr, ck.in_flight):
                            break
                        during.append(timed_step(tr))
                    ck.wait()
                    res = [r for r in ck.take_finished() if r["status"] in ("committed", "written")]
                    if tr.info.rank == 0:
                        durable.append(res[-1]["durable_ms"] if res else float("nan"))
                else:
                    durable.append(st.blocking_ms)
        for _ in range(args.gap):
            timed_step(tr)
    t_end = time.time()
    if ck is not None:
        if hasattr(ck, "close"):  # the sync Checkpointer holds nothing open
            ck.close()
        if tr.info.rank == 0:
            steps = fmt.committed_steps(d)
            nbytes = dir_bytes(d / fmt.step_dir_name(steps[0])) if steps else 0
    tr.ckpt = None
    # δ for a save is set by the slowest rank: every rank must return before the next step's
    # collectives can run.
    all_blocking: list[Any] = [None] * tr.info.world_size
    dist.all_gather_object(all_blocking, blocking)
    worst = [max(b[i] for b in all_blocking) for i in range(len(blocking))]
    ref_ms = summary(ref)["median"] if ref else None
    out: dict[str, Any] = {
        "ckpt": over,
        "blocking_ms_first": worst[0],
        "blocking_ms_steady": summary(worst[1:]),
        "blocking_ms_per_rank_steady": [summary(b[1:]) for b in all_blocking],
        "durable_ms_first": durable[0] if durable else None,
        "durable_ms_steady": summary(durable[1:]),
        "ref_step_ms": ref_ms,
        "steps_in_flight": len(during),
        "step_ms_in_flight": summary(during),
        "dip": (sum(during) / len(during) / ref_ms - 1) if during and ref_ms else None,
        "ckpt_bytes": nbytes,
        "window": [t_start, t_end],
    }
    steady = out["durable_ms_steady"]
    dur_ms = steady["median"] if steady else out["durable_ms_first"]
    if nbytes and dur_ms:
        out["gbps"] = nbytes / (dur_ms / 1e3) / 1e9
    if tr.info.rank == 0:
        shutil.rmtree(d, ignore_errors=True)  # keep the disk from filling across methods
    dist.barrier()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--suite", choices=sorted(SUITES), default="e1")
    ap.add_argument("--methods", default=None, help="comma list (default: the whole suite)")
    ap.add_argument("--saves", type=int, default=4)
    ap.add_argument("--baseline-steps", type=int, default=5)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--gap", type=int, default=1, help="steps between durable and next save")
    ap.add_argument("--max-inflight-steps", type=int, default=500)
    ap.add_argument("--root", default=None, help="checkpoint dir (local NVMe on the GPU box)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    info = init_distributed(timeout_s=1800)
    cfg = load_config(args.config)
    suite = SUITES[args.suite]
    partial = str(Path(args.out).with_suffix(".partial.json"))
    names = args.methods.split(",") if args.methods else list(suite)
    box = [args.root or (tempfile.mkdtemp(prefix="phoenix-e1-") if info.rank == 0 else None)]
    dist.broadcast_object_list(box, src=0)
    root = Path(box[0])
    sampler = None
    if info.local_rank == 0:
        sampler = MemSampler(Path(args.out).with_suffix(".mem.txt"))
    t_build = time.time()
    tr = Trainer(cfg, info)
    build_s = time.time() - t_build
    for _ in range(args.warmup_steps):
        timed_step(tr)
    dist.barrier()
    report: dict[str, Any] = {
        "env": env_info() if info.rank == 0 else None,
        "config": cfg.name,
        "config_dict": cfg.to_dict(),
        "params": tr.n_params,
        "world_size": info.world_size,
        "suite": args.suite,
        "args": vars(args),
        "build_s": build_s,
        "fio_gbps": fio_gbps() if info.rank == 0 else None,
        "methods": {},
    }
    for name in names:
        if info.rank == 0:
            print(f"[e1] {cfg.name} W={info.world_size}: {name}", flush=True)
        r = run_method(tr, cfg, name, suite[name], root, args)
        if info.rank == 0:
            report["methods"][name] = r
            if sampler is not None:
                # extra host memory this method needed: peak in its window over just before it
                w0 = r["window"][0]
                before = sampler.used_kib(w0 - 0.5, w0) or [0]
                used = sampler.used_kib(*r["window"]) or [0]
                r["peak_ram_gib"] = (max(used) - min(before)) / 2**20
            if r.get("gbps") and report["fio_gbps"]:
                r["pct_fio"] = 100 * r["gbps"] / report["fio_gbps"]
            write_json(partial, report)
            s = r["blocking_ms_steady"] or {"median": r["blocking_ms_first"]}
            print(
                f"[e1]   δ first {r['blocking_ms_first']:.1f} ms, steady {s['median']:.1f} ms;"
                f" durable {r['durable_ms_steady'] or r['durable_ms_first']}; dip {r['dip']};"
                f" {r['ckpt_bytes'] / 1e9:.2f} GB; peak RAM {r.get('peak_ram_gib', 0):.2f} GiB",
                flush=True,
            )
    if sampler is not None:
        sampler.stop()
    if info.rank == 0:  # the final name only once every method finished (bench_all skips it)
        report["complete"] = True
        write_json(args.out, report)
        Path(partial).unlink(missing_ok=True)
    tr.close()
    if info.rank == 0 and args.root is None:
        with contextlib.suppress(OSError):
            shutil.rmtree(root)
    shutdown_distributed()


if __name__ == "__main__":
    main()
    exit_process(0)
