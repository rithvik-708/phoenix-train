"""Minimal FSDP2 trainer.

Launch:
    torchrun --nproc-per-node=2 -m phoenix.train.trainer --config configs/tiny.yaml --steps 50 \
        --out runs/tiny-w2

The global batch is fixed in sequences, so grad_accum = global_batch / (W * micro_batch) and
the optimization is the same at any world size W.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import random
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor

from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.ckpt.checkpointer import Checkpointer, LoadResult, SaveStats
from phoenix.ckpt.dcp_ckpt import MODES as DCP_MODES
from phoenix.ckpt.dcp_ckpt import DcpCheckpointer
from phoenix.data.loader import TokenLoader
from phoenix.data.shards import DatasetManifest
from phoenix.ft import events
from phoenix.ft.heartbeat import EXIT_HANG, Heartbeat, Watchdog, kill_local
from phoenix.train.config import CKPT_MODES, SYNC_MODES, Config, load_config
from phoenix.train.metrics import JsonlLogger, mfu, peak_flops_for
from phoenix.train.model import Transformer, param_count

_T_IMPORTED = time.time()  # restart breakdown: everything before this is spawn + imports

# ----------------------------------------------------------------------------- setup helpers


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA on all devices


def set_determinism(enabled: bool) -> None:
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def nvtx(name: str) -> Iterator[None]:
    """NVTX range on CUDA (visible in nsys); a no-op on CPU."""
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


@dataclass
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    mesh: DeviceMesh


def init_distributed(timeout_s: float = 600.0) -> DistInfo:
    """Initialise the process group from torchrun-style env vars (single process if absent)."""
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29512")
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        # device_id (CUDA): NCCL communicators are created here, eagerly, not at the first
        # collective, so the restart breakdown's "rendezvous" phase includes NCCL init.
        dist.init_process_group(
            backend,
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=timeout_s),
            device_id=device if use_cuda else None,
        )
    mesh = init_device_mesh(device.type, (world,))
    return DistInfo(rank, world, local_rank, device, mesh)


def shutdown_distributed() -> None:
    """Line the ranks up, then destroy the process group.

    This does not stop gloo's worker threads (see exit_process): FSDP/DTensor objects still hold
    the group, and `shutdown()` on a gloo group doesn't join them.
    """
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def exit_process(code: int = 0) -> NoReturn:
    """Flush stdio and leave without running interpreter finalization.

    Workaround for an exit-time abort in torch's gloo backend ("terminate called without an
    active exception"). A `pt_gloo_runloop` worker can still be dropping its reference to a
    finished FSDP all-gather when the main thread reaches finalization. Dropping the last
    reference to a Python-owned tensor needs the GIL, which a non-main thread can't take during
    finalization, so the thread is unwound inside a noexcept destructor. On a starved CPU this
    hit ~1 in 6 W=3 runs. Call this only after every file is closed. See POSTMORTEM.md.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def mp_policy(precision: str) -> MixedPrecisionPolicy:
    if precision == "bf16":
        return MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    return MixedPrecisionPolicy()


def build_model(cfg: Config, info: DistInfo, init: bool = True) -> Transformer:
    """Build on the meta device, FSDP2-shard per block and at the root, then materialize only
    this rank's shards and fill them from the seeded init.

    Each parameter's full initial value is generated on CPU one at a time (the same values, in
    the same order, as Transformer.init_weights) and this rank keeps its slice, so the sharded
    parameters are bitwise those of a single-process run, at any W. Peak host memory is one
    full parameter (the 3b embedding: ~0.6 GB), not the whole model per rank.
    """
    with torch.device("meta"):
        model = Transformer(cfg.model)
    policy = mp_policy(cfg.train.precision)
    for block in model.layers:
        fully_shard(block, mesh=info.mesh, mp_policy=policy)
    fully_shard(model, mesh=info.mesh, mp_policy=policy)
    model.to_empty(device=info.device)
    model.reset_buffers(info.device)
    if init:
        init_model(model, cfg)
    return model


def init_model(model: Transformer, cfg: Config) -> None:
    """Fill the local shards from the seeded init. Skipped when resuming (the checkpoint
    overwrites every value): at 3b it costs ~15 s per rank per restart."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in model.init_values(cfg.train.seed):
            p = params[name]
            if isinstance(p, DTensor):
                # src_data_rank=None: every rank holds the full value; slice locally, no comms
                shard = distribute_tensor(
                    value.to(p.device), p.device_mesh, p.placements, src_data_rank=None
                )
                p.to_local().copy_(shard.to_local())
            else:
                p.copy_(value)


def cosine_lambda(cfg: Config) -> Any:
    t = cfg.train

    def fn(step: int) -> float:
        if step < t.warmup_steps:
            return (step + 1) / t.warmup_steps
        progress = min(1.0, (step - t.warmup_steps) / max(1, t.total_steps - t.warmup_steps))
        return t.min_lr_ratio + (1 - t.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return fn


def build_optimizer(
    cfg: Config, model: torch.nn.Module
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    t = cfg.train
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": t.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=t.lr,
        betas=t.betas,
        foreach=True,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(cfg))
    return opt, sched


# ----------------------------------------------------------------------------- training


@dataclass
class StepResult:
    loss: float
    grad_norm: float
    batch_hash: str


def build_loader(cfg: Config, info: DistInfo) -> TokenLoader:
    d, t = cfg.data, cfg.train
    if d.path is None:
        raise ValueError("config has no data.path; prepare one with `python -m phoenix.data.prep`")
    limit = None
    if d.cache_limit_mb is not None:
        limit = int(d.cache_limit_mb * 2**20 / info.world_size)  # per-rank share of the node
    return TokenLoader(
        d.path,
        seq_len=t.seq_len,
        global_batch=t.global_batch_seqs,
        seed=t.seed,
        rank=info.rank,
        world_size=info.world_size,
        block_shards=d.block_shards,
        cache_dir=d.cache_dir,
        cache_limit_bytes=limit,
        prefetch_blocks=d.prefetch_blocks,
        verify=d.verify_on_fetch,
    )


def make_checkpointer(
    cfg: Config,
    info: DistInfo,
    ckpt_dir: str | Path,
    ckpt_fault: Any = None,
    writer_fault: Any = None,
) -> Checkpointer:
    """The checkpointer cfg.ckpt.mode names. Collective: every rank calls it."""
    c = cfg.ckpt
    if c.mode == "async":
        return AsyncCheckpointer(
            ckpt_dir,
            keep=c.keep,
            rank=info.rank,
            world_size=info.world_size,
            balanced_dedup=c.dedup == "balanced",
            backpressure=c.backpressure,
            commit_timeout_s=c.commit_timeout_s,
            writer_fault=writer_fault,
            pin=c.pin,
            side_stream=c.side_stream,
            plan_cache=c.plan_cache,
        )
    if c.mode in DCP_MODES:
        return DcpCheckpointer(
            ckpt_dir, keep=c.keep, rank=info.rank, world_size=info.world_size, mode=c.mode
        )
    return Checkpointer(
        ckpt_dir,
        keep=c.keep,
        rank=info.rank,
        world_size=info.world_size,
        fault=ckpt_fault,
        balanced_dedup=c.dedup == "balanced",
    )


class Trainer:
    def __init__(
        self,
        cfg: Config,
        info: DistInfo,
        metrics_path: str | Path | None = None,
        ckpt_dir: str | Path | None = None,
        ckpt_fault: Any = None,
        writer_fault: Any = None,
        events_path: str | Path | None = None,
        init_weights: bool = True,
    ):
        """init_weights=False leaves parameters uninitialized for a resume to fill; call
        init_weights() if the resume finds no checkpoint."""
        self.cfg = cfg
        self.info = info
        self.attempt = events.attempt_id()
        # Rank 0 writes the run's events; any rank's watchdog may write its hang report.
        self.events_path = events_path
        self._heartbeat: Heartbeat | None = None
        self._watchdog: Watchdog | None = None
        set_determinism(cfg.train.deterministic)
        seed_everything(cfg.train.seed)
        self.model = build_model(cfg, info, init=init_weights)
        self.n_params = param_count(self.model)  # DTensor numel is the global count
        self.opt, self.sched = build_optimizer(cfg, self.model)
        self.data = build_loader(cfg, info)
        self.check_vocab(cfg, self.data.manifest)
        self.grad_accum = cfg.train.grad_accum(info.world_size)
        self.step = 0
        self.seek_ms = 0.0  # data-loader seek on the last resume
        self.logger = JsonlLogger(metrics_path, enabled=info.rank == 0)
        dev_name = torch.cuda.get_device_name(info.device) if info.device.type == "cuda" else None
        self.peak = peak_flops_for(dev_name)
        self.fwd_model: Any = torch.compile(self.model) if cfg.train.compile else self.model
        self.ckpt: Checkpointer | None = None
        if ckpt_dir is not None:
            self.ckpt = make_checkpointer(cfg, info, ckpt_dir, ckpt_fault, writer_fault)

    def init_weights(self) -> float:
        """Seeded init of the local shards (see init_model). Returns the time it took, ms."""
        t0 = time.perf_counter()
        init_model(self.model, self.cfg)
        return (time.perf_counter() - t0) * 1e3

    # ------------------------------------------------------------------ fault tolerance
    def event(self, name: str, **fields: Any) -> None:
        if self.info.rank == 0:
            events.emit(self.events_path, "rank0", name, attempt=self.attempt, **fields)

    def start_watchdog(self) -> None:
        """Heartbeat every step, watchdog on every rank (phoenix.ft.heartbeat). Needs the
        rendezvous store (MASTER_ADDR/MASTER_PORT); off at W=1 or ft.hang_timeout_s=0."""
        ft = self.cfg.ft
        if self.info.world_size == 1 or not ft.hang_timeout_s or self._watchdog is not None:
            return

        def client() -> Any:  # one connection per thread: the main one beats, the watchdog reads
            return dist.TCPStore(
                os.environ["MASTER_ADDR"],
                int(os.environ["MASTER_PORT"]),
                is_master=False,
                timeout=timedelta(seconds=max(2.0, ft.watchdog_interval_s * 2)),
            )

        ns = f"phoenix/{self.attempt}"
        self._heartbeat = Heartbeat(client(), ns, self.info.rank)
        self._heartbeat.beat(self.step)
        self._watchdog = Watchdog(
            client(),
            ns,
            self.info.rank,
            self.info.world_size,
            ft.hang_timeout_s,
            ft.watchdog_interval_s,
            on_hang=self._on_hang,
        )
        self._watchdog.start()

    def stop_watchdog(self) -> None:
        if self._watchdog is not None:
            self._watchdog.stop()
            self._watchdog = None
        self._heartbeat = None

    def _on_hang(self, silent: list[int], info: dict[int, dict[str, Any]]) -> None:
        # Report first, kill second: every healthy rank's watchdog fires within the same poll
        # interval, and each kills the others' processes. Killing first loses the reports
        # (seen in a W=3 chaos run: three SIGKILLs, no hang_detected).
        events.emit(
            self.events_path,
            f"rank{self.info.rank}",
            "hang_detected",
            attempt=self.attempt,
            silent=silent,
            steps={r: i.get("step") for r, i in info.items()},
            timeout_s=self.cfg.ft.hang_timeout_s,
        )
        print(
            f"[phoenix rank{self.info.rank}] watchdog: ranks {silent} silent for more than "
            f"{self.cfg.ft.hang_timeout_s:.0f}s; killing them and exiting",
            file=sys.stderr,
            flush=True,
        )
        kill_local(silent, info, self.info.rank)
        exit_process(EXIT_HANG)

    def _ckpt_results(self, stats: SaveStats | None) -> tuple[int, float] | None:
        """Turn this step's save outcomes into events (rank 0) and stderr alerts. Returns the
        newest (step, time-to-durable ms) committed by an async save, if any."""
        committed = None
        if stats is not None and stats.failed:
            self.event("ckpt_failed", step=stats.step, mode="sync", reason=stats.failed)
        elif stats is not None and self.cfg.ckpt.mode in SYNC_MODES and not stats.skipped:
            self.event("ckpt_committed", step=stats.step, blocking_ms=stats.blocking_ms)
        if isinstance(self.ckpt, (AsyncCheckpointer, DcpCheckpointer)):
            self.ckpt.poll()
            for r in self.ckpt.take_finished():
                if r["status"] == "committed":
                    committed = (r["step"], r["durable_ms"])
                    self.event("ckpt_committed", step=r["step"], durable_ms=r["durable_ms"])
                elif r["status"] != "written":
                    # Every rank reports its own failure: a non-zero rank's writer error is
                    # otherwise visible only as rank 0's "abandoned".
                    events.emit(
                        self.events_path,
                        f"rank{self.info.rank}",
                        "ckpt_failed",
                        attempt=self.attempt,
                        step=r.get("step"),
                        mode="async",
                        status=r["status"],
                        reason=r.get("error", ""),
                    )
        return committed

    # ------------------------------------------------------------------ checkpointing
    def save_checkpoint(self) -> SaveStats:
        if self.ckpt is None:
            raise RuntimeError("Trainer was built without ckpt_dir")
        with nvtx("ckpt/save"):
            return self.ckpt.save(
                self.step,
                self.model,
                self.opt,
                self.sched,
                state={"loader": self.data.state_dict(), "config": self.cfg.to_dict()},
                config_hash=self.cfg.config_hash(),
            )

    def wait_checkpoint(self) -> dict[str, Any] | None:
        """Async: block until this rank's in-flight save is finished (rank 0: committed or
        abandoned). Sync: nothing is ever in flight."""
        if isinstance(self.ckpt, (AsyncCheckpointer, DcpCheckpointer)):
            return self.ckpt.wait()
        return None

    def resume(self, step: int | None = None) -> LoadResult | None:
        """Restore model, optimizer, scheduler, RNG, loader position and step from the newest
        usable checkpoint (or exactly `step`). Returns None, changing nothing, if there is none."""
        if self.ckpt is None:
            raise RuntimeError("Trainer was built without ckpt_dir")
        res = self.ckpt.load(
            self.model, self.opt, self.sched, config_hash=self.cfg.config_hash(), step=step
        )
        if res is not None:
            t0 = time.perf_counter()
            self.data.load_state_dict(res.state["loader"])
            self.seek_ms = (time.perf_counter() - t0) * 1e3
            self.step = res.step
        return res

    @staticmethod
    def check_vocab(cfg: Config, manifest: DatasetManifest) -> None:
        if manifest.vocab_size > cfg.model.vocab_size:
            raise ValueError(
                f"dataset vocab {manifest.vocab_size} > model vocab {cfg.model.vocab_size} "
                f"({cfg.data.path}, tokenizer {manifest.tokenizer})"
            )

    def train_step(self) -> StepResult:
        t = self.cfg.train
        batch = self.data.next_batch()
        loss_sum = torch.zeros((), device=self.info.device, dtype=torch.float32)
        for x, y in batch.micro_batches(t.micro_batch_seqs):
            x, y = x.to(self.info.device), y.to(self.info.device)
            # FSDP2 reduce-scatters on every backward; set_requires_gradient_sync could skip it
            # on non-final micro-batches but we keep sync on for bitwise simplicity.
            with nvtx("fwd"):
                logits = self.fwd_model(x)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
            with nvtx("bwd"):
                (loss / self.grad_accum).backward()
            loss_sum += loss.detach()
        with nvtx("opt"):
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            if hasattr(grad_norm, "full_tensor"):
                grad_norm = grad_norm.full_tensor()
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.sched.step()
        # Every rank sees the same number of sequences, so the mean of rank means is the
        # global-batch mean. SUM then divide: gloo has no ReduceOp.AVG.
        loss_mean = loss_sum / self.grad_accum
        dist.all_reduce(loss_mean, op=dist.ReduceOp.SUM)
        loss_mean /= self.info.world_size
        self.step += 1
        return StepResult(float(loss_mean), float(grad_norm), batch.hash)

    def fit(self, until_step: int) -> list[float]:
        """Train until self.step == until_step (a resumed run continues to the same target).
        Returns the losses of the steps run by this call."""
        losses = []
        tokens_per_step = self.cfg.train.global_batch_seqs * self.cfg.train.seq_len
        every = self.cfg.ckpt.every if self.ckpt is not None else 0
        committed: tuple[int, float] | None = None
        self.start_watchdog()
        while self.step < until_step:
            lr = self.sched.get_last_lr()[0]
            t0 = time.perf_counter()
            res = self.train_step()
            if self.info.device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = tokens_per_step / dt
            losses.append(res.loss)
            ckpt_ms = None
            stats = None
            if every and self.step % every == 0:
                stats = self.save_checkpoint()
                ckpt_ms = stats.blocking_ms
            committed = self._ckpt_results(stats) or committed
            if self._heartbeat is not None:
                self._heartbeat.beat(self.step)
            if self.step % self.cfg.train.log_every == 0:
                self.logger.log(
                    {
                        "step": self.step,
                        "loss": res.loss,
                        "grad_norm": res.grad_norm,
                        "lr": lr,
                        "tokens_per_s": tps,
                        "step_time_ms": dt * 1e3,
                        "mfu": mfu(self.n_params, tps, self.info.world_size, self.peak),
                        "ckpt_blocking_ms": ckpt_ms,
                        # async: a save that committed since the last record, and how long it
                        # took from snapshot to commit (time-to-durable)
                        "ckpt_committed_step": committed[0] if committed else None,
                        "ckpt_durable_ms": committed[1] if committed else None,
                        "batch_hash": res.batch_hash,
                        "t": time.time(),
                        "attempt": self.attempt,
                    }
                )
                committed = None
            if self.info.rank == 0 and self.step % 10 == 0:
                print(f"step {self.step:5d} loss {res.loss:.4f} tok/s {tps:,.0f}", flush=True)
        self.stop_watchdog()  # close() may wait out a long final save; that is not a hang
        return losses

    def close(self) -> None:
        """Finish an in-flight checkpoint and stop its writer, then close the logs. Call before
        exit_process(): os._exit skips every other cleanup."""
        self.stop_watchdog()
        if isinstance(self.ckpt, (AsyncCheckpointer, DcpCheckpointer)):
            self.ckpt.close()
            self._ckpt_results(None)  # the final save, committed inside close()
        self.logger.close()
        self.data.close()


def _write_pidfile(rank: int) -> None:
    """For the chaos injector: which pid is rank r in the current attempt."""
    d = os.environ.get(events.PIDDIR_ENV)
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        tmp = Path(d) / f".rank{rank}.pid.tmp"
        tmp.write_text(f"{os.getpid()} {events.attempt_id()}\n")
        os.replace(tmp, Path(d) / f"rank{rank}.pid")


def main(argv: list[str] | None = None) -> None:
    t_main = time.time()
    ap = argparse.ArgumentParser(description="phoenix-train FSDP2 trainer")
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="default: train.total_steps")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--timeout-s", type=float, default=600.0, help="process-group timeout")
    ap.add_argument("--ckpt-dir", default=None, help="default: <out>/ckpt")
    ap.add_argument("--ckpt-every", type=int, default=None, help="override ckpt.every")
    ap.add_argument("--ckpt-mode", choices=CKPT_MODES, default=None, help="ckpt.mode")
    ap.add_argument("--hang-timeout-s", type=float, default=None, help="ft.hang_timeout_s")
    ap.add_argument(
        "--resume",
        default="auto",
        help="auto (newest usable checkpoint, else start fresh), none, or a step number",
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.ckpt_every is not None:
        cfg = dataclasses.replace(cfg, ckpt=dataclasses.replace(cfg.ckpt, every=args.ckpt_every))
    if args.ckpt_mode is not None:
        cfg = dataclasses.replace(cfg, ckpt=dataclasses.replace(cfg.ckpt, mode=args.ckpt_mode))
    if args.hang_timeout_s is not None:
        cfg = dataclasses.replace(
            cfg, ft=dataclasses.replace(cfg.ft, hang_timeout_s=args.hang_timeout_s)
        )
    out = Path(args.out)
    events_path = os.environ.get(events.EVENTS_ENV) or str(out / "events.jsonl")
    _write_pidfile(int(os.environ.get("RANK", 0)))
    t0 = time.time()
    info = init_distributed(args.timeout_s)
    t_init = time.time()
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out / "ckpt"
    # Resuming: skip the seeded init (the checkpoint overwrites it), unless nothing loads.
    trainer = Trainer(
        cfg,
        info,
        metrics_path=out / "metrics.jsonl",
        ckpt_dir=ckpt_dir,
        events_path=events_path,
        init_weights=args.resume == "none",
    )
    t_build = time.time()
    res = None
    seek_ms = 0.0
    if args.resume != "none":
        res = trainer.resume(None if args.resume == "auto" else int(args.resume))
        if res is not None:
            seek_ms = trainer.seek_ms
            if info.rank == 0:
                print(
                    f"[phoenix] resumed from {res.path} (step {res.step}, saved at "
                    f"W={res.saved_world_size}, now W={info.world_size}) in {res.load_ms:.0f} ms"
                    + (f"; skipped {res.skipped}" if res.skipped else ""),
                    flush=True,
                )
    init_ms = 0.0
    if res is None and args.resume != "none":
        init_ms = trainer.init_weights()  # fresh start: nothing to resume from
    t_resume = time.time()
    # Restart-time breakdown (spec 3.4), rank 0's view. The first step's extra time over a
    # steady step (warmup / torch.compile) comes from metrics.jsonl: see phoenix.chaos.goodput.
    launch_t = os.environ.get(events.LAUNCH_T_ENV)
    proc_t = events.process_start_time()
    in_agent_restart = "." in trainer.attempt  # torchrun restarted us: launch_t is stale
    phases = {
        "spawn": (proc_t - float(launch_t)) * 1e3
        if launch_t and proc_t and not in_agent_restart
        else None,
        "import": (_T_IMPORTED - proc_t) * 1e3 if proc_t else None,
        "rendezvous": (t_init - t0) * 1e3,
        "build": (t_build - t_init) * 1e3,
        "ckpt_read": res.read_ms if res else 0.0,
        "reshard": res.reshard_ms if res else 0.0,
        "data_seek": seek_ms,
        "init": init_ms,  # fresh start only; a resume skips the seeded init
        "other": ((t0 - t_main) + (t_resume - t_build)) * 1e3
        - ((res.read_ms + res.reshard_ms) if res else 0.0)
        - seek_ms
        - init_ms,
    }
    trainer.event(
        "startup",
        world_size=info.world_size,
        resumed_step=res.step if res else None,
        saved_world_size=res.saved_world_size if res else None,
        skipped=res.skipped if res else [],
        phases_ms=phases,
        pid=os.getpid(),
    )
    if info.rank == 0:
        print(
            f"[phoenix] config={cfg.name} hash={cfg.config_hash()[:12]} W={info.world_size} "
            f"params={trainer.n_params / 1e6:.2f}M grad_accum={trainer.grad_accum} "
            f"device={info.device} attempt={trainer.attempt}",
            flush=True,
        )
    target = args.steps or cfg.train.total_steps
    trainer.fit(target)
    trainer.close()
    trainer.event("finished", step=trainer.step)
    shutdown_distributed()


if __name__ == "__main__":
    main()
    exit_process(0)  # see exit_process: avoids an exit-time gloo abort
