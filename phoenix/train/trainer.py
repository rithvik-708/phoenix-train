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

from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.ckpt.checkpointer import Checkpointer, LoadResult, SaveStats
from phoenix.data.loader import TokenLoader
from phoenix.data.shards import DatasetManifest
from phoenix.train.config import Config, load_config
from phoenix.train.metrics import JsonlLogger, mfu, peak_flops_for
from phoenix.train.model import Transformer, param_count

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
        dist.init_process_group(
            backend, rank=rank, world_size=world, timeout=timedelta(seconds=timeout_s)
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


def build_model(cfg: Config, info: DistInfo) -> Transformer:
    """Seeded init on the full model, then FSDP2-shard per block and at the root.

    Every rank builds the same full model from the same seed before sharding, so the sharded
    parameters are identical to a single-process run. Fine at tiny..1b on CPU RAM; the 3b path
    will move to meta-device init (week 7).
    """
    model = Transformer(cfg.model)
    model.init_weights(cfg.train.seed)
    model.to(info.device)
    policy = mp_policy(cfg.train.precision)
    for block in model.layers:
        fully_shard(block, mesh=info.mesh, mp_policy=policy)
    fully_shard(model, mesh=info.mesh, mp_policy=policy)
    return model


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


class Trainer:
    def __init__(
        self,
        cfg: Config,
        info: DistInfo,
        metrics_path: str | Path | None = None,
        ckpt_dir: str | Path | None = None,
        ckpt_fault: Any = None,
        writer_fault: Any = None,
    ):
        self.cfg = cfg
        self.info = info
        set_determinism(cfg.train.deterministic)
        seed_everything(cfg.train.seed)
        self.model = build_model(cfg, info)
        self.n_params = param_count(self.model)  # DTensor numel is the global count
        self.opt, self.sched = build_optimizer(cfg, self.model)
        self.data = build_loader(cfg, info)
        self.check_vocab(cfg, self.data.manifest)
        self.grad_accum = cfg.train.grad_accum(info.world_size)
        self.step = 0
        self.logger = JsonlLogger(metrics_path, enabled=info.rank == 0)
        dev_name = torch.cuda.get_device_name(info.device) if info.device.type == "cuda" else None
        self.peak = peak_flops_for(dev_name)
        self.fwd_model: Any = torch.compile(self.model) if cfg.train.compile else self.model
        self.ckpt: Checkpointer | None = None
        if ckpt_dir is not None:
            c = cfg.ckpt
            if c.mode == "async":
                self.ckpt = AsyncCheckpointer(
                    ckpt_dir,
                    keep=c.keep,
                    rank=info.rank,
                    world_size=info.world_size,
                    balanced_dedup=c.dedup == "balanced",
                    backpressure=c.backpressure,
                    commit_timeout_s=c.commit_timeout_s,
                    writer_fault=writer_fault,
                )
            else:
                self.ckpt = Checkpointer(
                    ckpt_dir,
                    keep=c.keep,
                    rank=info.rank,
                    world_size=info.world_size,
                    fault=ckpt_fault,
                    balanced_dedup=c.dedup == "balanced",
                )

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
        if isinstance(self.ckpt, AsyncCheckpointer):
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
            self.data.load_state_dict(res.state["loader"])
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
            if every and self.step % every == 0:
                ckpt_ms = self.save_checkpoint().blocking_ms
            if isinstance(self.ckpt, AsyncCheckpointer):
                self.ckpt.poll()
                for r in self.ckpt.take_finished():
                    if r["status"] == "committed":
                        committed = (r["step"], r["durable_ms"])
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
                    }
                )
                committed = None
            if self.info.rank == 0 and self.step % 10 == 0:
                print(f"step {self.step:5d} loss {res.loss:.4f} tok/s {tps:,.0f}", flush=True)
        return losses

    def close(self) -> None:
        """Finish an in-flight checkpoint and stop its writer, then close the logs. Call before
        exit_process(): os._exit skips every other cleanup."""
        if isinstance(self.ckpt, AsyncCheckpointer):
            self.ckpt.close()
        self.logger.close()
        self.data.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="phoenix-train FSDP2 trainer")
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="default: train.total_steps")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--ckpt-dir", default=None, help="default: <out>/ckpt")
    ap.add_argument("--ckpt-every", type=int, default=None, help="override ckpt.every")
    ap.add_argument("--ckpt-mode", choices=("async", "sync"), default=None, help="ckpt.mode")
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
    info = init_distributed(args.timeout_s)
    out = Path(args.out)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out / "ckpt"
    trainer = Trainer(cfg, info, metrics_path=out / "metrics.jsonl", ckpt_dir=ckpt_dir)
    if args.resume != "none":
        res = trainer.resume(None if args.resume == "auto" else int(args.resume))
        if res is not None and info.rank == 0:
            print(
                f"[phoenix] resumed from {res.path} (step {res.step}, saved at "
                f"W={res.saved_world_size}, now W={info.world_size}) in {res.load_ms:.0f} ms"
                + (f"; skipped {res.skipped}" if res.skipped else ""),
                flush=True,
            )
    if info.rank == 0:
        print(
            f"[phoenix] config={cfg.name} hash={cfg.config_hash()[:12]} W={info.world_size} "
            f"params={trainer.n_params / 1e6:.2f}M grad_accum={trainer.grad_accum} "
            f"device={info.device}",
            flush=True,
        )
    trainer.fit(args.steps or cfg.train.total_steps)
    trainer.close()
    shutdown_distributed()


if __name__ == "__main__":
    main()
    exit_process(0)  # see exit_process: avoids an exit-time gloo abort
