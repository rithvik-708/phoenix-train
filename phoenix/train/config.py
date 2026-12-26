"""Run configuration: one YAML file per model size, loaded into frozen dataclasses."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# World sizes the elastic story must support. The global batch must split evenly for all of them.
SUPPORTED_WORLD_SIZES = (1, 2, 3, 4)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 4
    ffn_hidden: int = 688
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if self.n_heads % self.n_kv_heads:
            raise ValueError(
                f"n_heads={self.n_heads} not divisible by n_kv_heads={self.n_kv_heads}"
            )
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head_dim must be even for RoPE")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1234
    seq_len: int = 128
    global_batch_seqs: int = 24  # fixed across world sizes -> identical optimization at any W
    micro_batch_seqs: int = 2
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    total_steps: int = 200
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    # "fp32" or "bf16" (bf16 params, fp32 reductions). tiny/CPU defaults to fp32.
    precision: str = "fp32"
    compile: bool = False
    deterministic: bool = True
    log_every: int = 1

    def __post_init__(self) -> None:
        if self.precision not in ("fp32", "bf16"):
            raise ValueError(f"precision must be fp32 or bf16, got {self.precision!r}")
        for w in SUPPORTED_WORLD_SIZES:
            if self.global_batch_seqs % (w * self.micro_batch_seqs):
                raise ValueError(
                    f"global_batch_seqs={self.global_batch_seqs} must be divisible by "
                    f"world_size*micro_batch_seqs for every W in {SUPPORTED_WORLD_SIZES} "
                    f"(fails at W={w}, micro_batch={self.micro_batch_seqs})"
                )

    def grad_accum(self, world_size: int) -> int:
        per_rank, rem = divmod(self.global_batch_seqs, world_size)
        if rem or per_rank % self.micro_batch_seqs:
            raise ValueError(
                f"global batch {self.global_batch_seqs} does not split over W={world_size} "
                f"with micro_batch={self.micro_batch_seqs}"
            )
        return per_rank // self.micro_batch_seqs


@dataclass(frozen=True)
class DataConfig:
    path: str | None = None  # dataset dir with manifest.json (phoenix.data.prep)
    block_shards: int = 4  # two-level shuffle: shards per block
    # Cache: None = read the source dir directly (mmap). Otherwise per-rank LRU cache dirs.
    cache_dir: str | None = None
    cache_limit_mb: float | None = None  # per node; split evenly across ranks
    prefetch_blocks: int = 1
    verify_on_fetch: bool = True


# "async"/"sync": phoenix (weeks 5/3). "dcp*": PyTorch DCP baselines (phoenix.ckpt.dcp_ckpt).
CKPT_MODES = ("async", "sync", "dcp", "dcp_async", "dcp_async_proc")
SYNC_MODES = ("sync", "dcp")  # save() returns once the checkpoint is committed


@dataclass(frozen=True)
class CkptConfig:
    every: int = 0  # save every N steps; 0 = never
    keep: int = 3  # committed checkpoints to retain
    mode: str = "async"  # "async": writer process (week 5); "sync": everything inline (week 3)
    backpressure: str = "block"  # async, previous save still running: "block" or "skip"
    dedup: str = "balanced"  # who writes replicated tensors: "balanced" (worst-fit) or "rank0"
    commit_timeout_s: float = 600.0  # async: rank 0 gives up waiting for the other ranks
    # Async ablation switches (E2); all on by default. pin and side_stream matter on GPU only.
    pin: bool = True  # page-lock the staging buffer (cudaHostRegister)
    side_stream: bool = True  # device-to-host copies on a side stream, not the current one
    plan_cache: bool = True  # reuse the byte layout while tensor shapes stay the same

    def __post_init__(self) -> None:
        if self.every < 0 or self.keep < 1:
            raise ValueError(f"ckpt.every must be >= 0 and ckpt.keep >= 1, got {self}")
        if self.mode not in CKPT_MODES:
            raise ValueError(f"ckpt.mode must be one of {CKPT_MODES}, got {self.mode!r}")
        if self.backpressure not in ("block", "skip"):
            raise ValueError(
                f"ckpt.backpressure must be 'block' or 'skip', got {self.backpressure!r}"
            )
        if self.dedup not in ("balanced", "rank0"):
            raise ValueError(f"ckpt.dedup must be 'balanced' or 'rank0', got {self.dedup!r}")


@dataclass(frozen=True)
class FtConfig:
    # Every rank bumps a heartbeat key in the rendezvous TCPStore each step; a watchdog thread
    # on every rank aborts the attempt if any rank has been silent this long. 0 disables it.
    # Must exceed the slowest step plus a blocking save; it only arms once every rank has
    # beaten, so startup and checkpoint loading don't count.
    hang_timeout_s: float = 300.0
    watchdog_interval_s: float = 1.0

    def __post_init__(self) -> None:
        if self.hang_timeout_s < 0 or self.watchdog_interval_s <= 0:
            raise ValueError(f"ft timeouts must be positive, got {self}")
        if self.hang_timeout_s and self.hang_timeout_s < 2 * self.watchdog_interval_s:
            raise ValueError("ft.hang_timeout_s must be at least 2 x ft.watchdog_interval_s")


# Fields that change where data lives, how it is fetched or how often state is saved, never what
# is computed: not part of config_hash, so a resumed run may move its dataset or cache or change
# its checkpoint cadence. Which dataset is checked separately: the loader state carries its
# dataset_id (content hash) and refuses a different one.
_HASH_EXCLUDE = {
    "data": {"path", "cache_dir", "cache_limit_mb", "prefetch_blocks", "verify_on_fetch"},
    "ckpt": {
        "every",
        "keep",
        "mode",
        "backpressure",
        "dedup",
        "commit_timeout_s",
        "pin",
        "side_stream",
        "plan_cache",
    },
    "ft": {"hang_timeout_s", "watchdog_interval_s"},
}


@dataclass(frozen=True)
class Config:
    name: str = "tiny"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    ckpt: CkptConfig = field(default_factory=CkptConfig)
    ft: FtConfig = field(default_factory=FtConfig)

    def __post_init__(self) -> None:
        if self.train.seq_len > self.model.max_seq_len:
            raise ValueError(f"seq_len={self.train.seq_len} > max_seq_len={self.model.max_seq_len}")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def config_hash(self) -> str:
        """sha256 of the canonical JSON form. Stored in checkpoint manifests; resume checks it."""
        d = self.to_dict()
        for section, keys in _HASH_EXCLUDE.items():
            for k in keys:
                d[section].pop(k, None)
            if not d[section]:
                del d[section]  # adding a section of excluded fields must not change the hash
        blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


def _build(cls: type, raw: dict[str, Any] | None) -> Any:
    raw = dict(raw or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    if "betas" in raw:
        raw["betas"] = tuple(raw["betas"])
    return cls(**raw)


def from_dict(raw: dict[str, Any], **train_overrides: Any) -> Config:
    train_raw = {**(raw.get("train") or {}), **train_overrides}
    return Config(
        name=raw.get("name", "unnamed"),
        model=_build(ModelConfig, raw.get("model")),
        train=_build(TrainConfig, train_raw),
        data=_build(DataConfig, raw.get("data")),
        ckpt=_build(CkptConfig, raw.get("ckpt")),
        ft=_build(FtConfig, raw.get("ft")),
    )


def load_config(path: str | Path, **train_overrides: Any) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return from_dict(raw, **train_overrides)
