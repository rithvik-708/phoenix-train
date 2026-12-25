"""Helpers for spawning W gloo ranks inside a test."""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from typing import Any

import torch
import torch.multiprocessing as mp

from phoenix.train.config import Config, from_dict
from phoenix.train.trainer import exit_process

# Small enough that a 3-rank test takes seconds on a laptop CPU.
SMALL_MODEL = {
    "vocab_size": 2048,
    "d_model": 128,
    "n_layers": 2,
    "n_heads": 4,
    "n_kv_heads": 2,
    "ffn_hidden": 350,  # 350 % 3 == 350 % 4 == 2: uneven last shard
    "max_seq_len": 64,
}


def small_config(
    data_path: str,
    data: dict[str, Any] | None = None,
    ckpt: dict[str, Any] | None = None,
    **train: Any,
) -> Config:
    base = {"seq_len": 64, "global_batch_seqs": 24, "micro_batch_seqs": 2, "warmup_steps": 5}
    return from_dict(
        {
            "name": "test-small",
            "model": SMALL_MODEL,
            "train": {**base, **train},
            "data": {"path": data_path, "block_shards": 2, **(data or {})},
            "ckpt": ckpt or {},
        }
    )


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _entry(rank: int, fn: Callable[..., None], world: int, port: int, args: tuple) -> None:
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    torch.set_num_threads(1)
    fn(rank, world, *args)
    exit_process(0)  # skip finalization: see exit_process. Exceptions still propagate above.


def run_distributed(fn: Callable[..., None], world: int, *args: Any) -> None:
    """Run fn(rank, world, *args) on `world` gloo processes. fn must be importable."""
    mp.spawn(_entry, args=(fn, world, free_port(), args), nprocs=world, join=True)
