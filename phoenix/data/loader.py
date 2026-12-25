"""Deterministic streaming loader with O(1)-size resumable state.

State is {epoch, samples_consumed}: two integers. Resume seeks straight to that stream
position; nothing is replayed or re-read. The same state resumes at any world size, because
the global batch at stream position P is order[P : P+B] no matter who computes which part.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from phoenix.data.cache import ShardCache
from phoenix.data.order import GlobalOrder, batch_hash, rank_slice
from phoenix.data.shards import DatasetManifest, open_shard

STATE_VERSION = 1


@dataclass
class Batch:
    global_ids: np.ndarray  # all B sample ids of this global step
    ids: np.ndarray  # this rank's slice
    inputs: torch.Tensor  # [B/W, seq_len] int64
    targets: torch.Tensor  # [B/W, seq_len] int64

    @property
    def hash(self) -> str:
        return batch_hash(self.global_ids)

    def micro_batches(self, micro: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        n = self.inputs.shape[0]
        if n % micro:
            raise ValueError(f"rank batch {n} not divisible by micro batch {micro}")
        return [
            (self.inputs[i : i + micro], self.targets[i : i + micro]) for i in range(0, n, micro)
        ]


class TokenLoader:
    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        global_batch: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        block_shards: int = 4,
        cache_dir: str | Path | None = None,
        cache_limit_bytes: int | None = None,
        prefetch_blocks: int = 1,
        verify: bool = True,
    ) -> None:
        if global_batch % world_size:
            raise ValueError(f"global batch {global_batch} not divisible by W={world_size}")
        self.path = Path(path)
        self.manifest = DatasetManifest.load(self.path)
        self.seq_len = seq_len
        self.global_batch = global_batch
        self.seed = seed
        self.rank, self.world_size = rank, world_size
        self.order = GlobalOrder(self.manifest.shard_samples(seq_len), seed, block_shards)
        self.prefetch_blocks = prefetch_blocks
        self.position = 0  # samples consumed since epoch 0 started
        self.cache: ShardCache | None = None
        if cache_dir is not None:
            max_shard = max(s.nbytes for s in self.manifest.shards)
            # A batch can straddle two blocks, and prefetch fills the next prefetch_blocks.
            floor = (1 + max(1, prefetch_blocks)) * block_shards * max_shard
            limit = cache_limit_bytes if cache_limit_bytes is not None else floor
            if limit < floor:
                raise ValueError(
                    f"cache limit {limit} B < floor {floor} B "
                    f"(= (1 + max(1, prefetch_blocks={prefetch_blocks})) x block_shards="
                    f"{block_shards} x largest shard {max_shard} B); it would thrash"
                )
            self.cache = ShardCache(
                self.manifest,
                self.path,
                # Namespaced by content: a cache dir reused for another dataset (same shard
                # names and sizes, different tokens) must never serve the old files.
                Path(cache_dir) / self.manifest.dataset_id / f"rank{rank}",
                limit,
                verify=verify,
                prefetch=prefetch_blocks > 0,
            )
        self._direct: dict[int, np.memmap] = {}

    # ------------------------------------------------------------------ state
    @property
    def num_samples(self) -> int:
        return self.order.num_samples

    def state_dict(self) -> dict[str, Any]:
        epoch, consumed = divmod(self.position, self.num_samples)
        return {
            "epoch": epoch,
            "samples_consumed": consumed,
            # Validation only: what the two integers are relative to.
            "version": STATE_VERSION,
            "seed": self.seed,
            "seq_len": self.seq_len,
            "dataset_id": self.manifest.dataset_id,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key, mine in (
            ("version", STATE_VERSION),
            ("seed", self.seed),
            ("seq_len", self.seq_len),
            ("dataset_id", self.manifest.dataset_id),
        ):
            if state.get(key) != mine:
                raise ValueError(f"loader state {key}={state.get(key)!r} != current {mine!r}")
        if not 0 <= state["samples_consumed"] < self.num_samples:
            raise ValueError("samples_consumed out of range")
        self.position = state["epoch"] * self.num_samples + state["samples_consumed"]

    # ------------------------------------------------------------------ reading
    def _shard(self, i: int) -> np.memmap:
        if self.cache is not None:
            return self.cache.get(i)
        if i not in self._direct:
            self._direct[i] = open_shard(
                self.path / self.manifest.shards[i].name, self.manifest.dtype
            )
        return self._direct[i]

    def read(self, ids: np.ndarray) -> torch.Tensor:
        """Token windows [len(ids), seq_len+1] for global sample ids, in the given order."""
        L = self.seq_len
        out = np.empty((len(ids), L + 1), dtype=np.int64)
        shard, local = self.order.locate(ids)
        for s in np.unique(shard):
            mm = self._shard(int(s))
            for row in np.nonzero(shard == s)[0]:
                start = int(local[row]) * L
                out[row] = mm[start : start + L + 1]
        return torch.from_numpy(out)

    def _upcoming_shards(self) -> list[int]:
        """Shards of the current block, then the next prefetch_blocks blocks (stream order)."""
        epoch, pos = divmod(self.position, self.num_samples)
        b = self.order.block_of(epoch, pos)
        out: list[int] = []
        for _ in range(1 + self.prefetch_blocks):
            if b >= self.order.num_blocks(epoch):
                epoch, b = epoch + 1, 0
            out.extend(self.order.block_shard_ids(epoch, b))
            b += 1
        return out

    def next_batch(self) -> Batch:
        gids = self.order.ids_in_stream(self.position, self.global_batch)
        mine = rank_slice(gids, self.rank, self.world_size)
        if self.cache is not None:
            needed = set(self.order.locate(mine)[0].tolist())
            epoch, pos = divmod(self.position, self.num_samples)
            block_now = self.order.block_shard_ids(epoch, self.order.block_of(epoch, pos))
            self.cache.protect(needed | set(block_now))
        tokens = self.read(mine)
        self.position += self.global_batch
        if self.cache is not None:
            self.cache.prefetch(self._upcoming_shards())
        return Batch(gids, mine, tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous())

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()
        self._direct.clear()
