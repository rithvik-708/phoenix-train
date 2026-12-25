"""Global sample order that does not depend on world size, with O(1) seek.

The data is one infinite stream: epoch 0's permutation, then epoch 1's, and so on. Global step s
reads stream positions [s·B, (s+1)·B), so a batch may straddle an epoch boundary and no sample
is dropped or duplicated. Which rank computes which sample changes with W; the samples don't.

Two-level shuffle (SPEC §3.3), cache-friendly:
  1. permute the shard order per epoch (Fisher-Yates driven by splitmix64),
  2. group consecutive shards into blocks of `block_shards`,
  3. permute the samples inside each block with a keyed Feistel network (cycle-walking).

Everything is pure 64-bit integer arithmetic (splitmix64 + Feistel), so:
  - the order never depends on the NumPy version (NumPy's Generator streams aren't guaranteed
    stable across releases, and this order is effectively part of the checkpoint format);
  - mapping a stream position to a sample id costs O(1) per sample plus O(S) once per epoch
    (S = number of shards), regardless of how far into the epoch we are. Nothing of size N
    is ever materialized.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import xxhash

MASK64 = (1 << 64) - 1
_FEISTEL_ROUNDS = 6

_C0 = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)


def splitmix64(x: int) -> int:
    """Scalar splitmix64 finalizer on Python ints."""
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def splitmix64_np(x: np.ndarray) -> np.ndarray:
    """Vectorized splitmix64 on uint64 arrays (wrapping arithmetic)."""
    z = x.astype(np.uint64) + _C0
    z = (z ^ (z >> np.uint64(30))) * _C1
    z = (z ^ (z >> np.uint64(27))) * _C2
    return z ^ (z >> np.uint64(31))


def derive_key(*parts: int) -> int:
    h = 0x5EED
    for p in parts:
        h = splitmix64(h ^ (int(p) & MASK64))
    return h


def shuffled(n: int, key: int) -> list[int]:
    """Fisher-Yates permutation of range(n) driven by a splitmix64 stream (for small n)."""
    out = list(range(n))
    state = key
    for i in range(n - 1, 0, -1):
        state = splitmix64(state)
        j = state % (i + 1)  # modulo bias ~ i/2^64: negligible
        out[i], out[j] = out[j], out[i]
    return out


def feistel_permute(x: np.ndarray, n: int, key: int) -> np.ndarray:
    """Bijection on [0, n) applied elementwise to x (all x < n).

    Balanced Feistel network on [0, 2^bits) with bits even and 2^bits >= n, plus cycle-walking:
    re-apply until the value lands in [0, n). Because the network is a permutation of the larger
    domain, cycle-walking yields a permutation of [0, n); expected walks < 4.
    """
    x = np.asarray(x, dtype=np.uint64)
    if n <= 1:
        return np.zeros_like(x)
    bits = max(2, (n - 1).bit_length())
    bits += bits & 1
    half = np.uint64(bits // 2)
    m = np.uint64((1 << (bits // 2)) - 1)
    round_keys = [np.uint64(derive_key(key, r)) for r in range(_FEISTEL_ROUNDS)]

    def once(v: np.ndarray) -> np.ndarray:
        left, right = v >> half, v & m
        for k in round_keys:
            left, right = right, left ^ (splitmix64_np(right ^ k) & m)
        return (left << half) | right

    out = once(x)
    bad = out >= np.uint64(n)
    while bad.any():
        out[bad] = once(out[bad])
        bad = out >= np.uint64(n)
    return out


def samples_in_shard(ntokens: int, seq_len: int) -> int:
    """Fixed windows of seq_len+1 tokens (inputs + shifted targets) that fit inside one shard."""
    return max(0, (ntokens - 1) // seq_len)


@dataclass(frozen=True)
class _EpochLayout:
    shard_order: tuple[int, ...]  # shard indices in this epoch's order
    block_offsets: tuple[int, ...]  # start position of each block within the epoch (+ total)
    blocks: tuple[tuple[int, ...], ...]  # shard indices in each block
    block_prefix: tuple[tuple[int, ...], ...]  # per block: cumulative samples of its shards


class GlobalOrder:
    """Maps stream positions to global sample ids. World-size independent by construction.

    Global sample id g refers to shard k, local window l, where shards are laid out in manifest
    order: g = shard_offset[k] + l.
    """

    def __init__(self, shard_samples: list[int], seed: int, block_shards: int = 4) -> None:
        if block_shards < 1:
            raise ValueError("block_shards must be >= 1")
        self.shard_samples = [int(c) for c in shard_samples]
        self.num_samples = sum(self.shard_samples)
        if self.num_samples == 0:
            raise ValueError("dataset has no samples at this seq_len")
        self.seed = seed
        self.block_shards = block_shards
        self.shard_offset = np.concatenate([[0], np.cumsum(self.shard_samples)]).astype(np.int64)
        self._layout = lru_cache(maxsize=4)(self._build_layout)

    def _build_layout(self, epoch: int) -> _EpochLayout:
        order = shuffled(len(self.shard_samples), derive_key(self.seed, epoch, 0xB10C))
        blocks = tuple(
            tuple(order[i : i + self.block_shards]) for i in range(0, len(order), self.block_shards)
        )
        offsets = [0]
        prefixes = []
        for b in blocks:
            pre = [0]
            for s in b:
                pre.append(pre[-1] + self.shard_samples[s])
            prefixes.append(tuple(pre))
            offsets.append(offsets[-1] + pre[-1])
        return _EpochLayout(tuple(order), tuple(offsets), blocks, tuple(prefixes))

    def block_of(self, epoch: int, pos: int) -> int:
        lay = self._layout(epoch)
        return bisect.bisect_right(lay.block_offsets, pos) - 1

    def block_shard_ids(self, epoch: int, block: int) -> tuple[int, ...]:
        lay = self._layout(epoch)
        return lay.blocks[block] if 0 <= block < len(lay.blocks) else ()

    def num_blocks(self, epoch: int) -> int:
        return len(self._layout(epoch).blocks)

    def ids_in_epoch(self, epoch: int, positions: np.ndarray) -> np.ndarray:
        """Global sample ids at positions (each in [0, N)) of `epoch`'s permutation."""
        pos = np.asarray(positions, dtype=np.int64)
        if pos.size and (pos.min() < 0 or pos.max() >= self.num_samples):
            raise IndexError("position outside epoch")
        lay = self._layout(epoch)
        offs = np.asarray(lay.block_offsets, dtype=np.int64)
        blk = np.searchsorted(offs, pos, side="right") - 1
        out = np.empty_like(pos)
        for b in np.unique(blk):
            sel = blk == b
            n_b = int(offs[b + 1] - offs[b])
            j = pos[sel] - offs[b]
            jp = feistel_permute(j, n_b, derive_key(self.seed, epoch, int(b))).astype(np.int64)
            pre = np.asarray(lay.block_prefix[b], dtype=np.int64)
            k = np.searchsorted(pre, jp, side="right") - 1
            shards = np.asarray(lay.blocks[b], dtype=np.int64)[k]
            out[sel] = self.shard_offset[shards] + (jp - pre[k])
        return out

    def ids_in_stream(self, start: int, count: int) -> np.ndarray:
        """Global sample ids at stream positions [start, start+count), crossing epochs."""
        n = self.num_samples
        out = np.empty(count, dtype=np.int64)
        done = 0
        while done < count:
            epoch, within = divmod(start + done, n)
            take = min(count - done, n - within)
            out[done : done + take] = self.ids_in_epoch(
                epoch, np.arange(within, within + take, dtype=np.int64)
            )
            done += take
        return out

    def locate(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Global sample ids -> (shard index, local window index)."""
        ids = np.asarray(ids, dtype=np.int64)
        shard = np.searchsorted(self.shard_offset, ids, side="right") - 1
        return shard, ids - self.shard_offset[shard]


def rank_slice(ids: np.ndarray, rank: int, world_size: int) -> np.ndarray:
    """Rank r of W takes positions [r·B/W, (r+1)·B/W) of the global batch."""
    b = len(ids)
    if b % world_size:
        raise ValueError(f"global batch {b} not divisible by world size {world_size}")
    per = b // world_size
    return ids[rank * per : (rank + 1) * per]


def batch_hash(ids: np.ndarray) -> str:
    """xxhash64 of the sorted global sample ids: the proof hook for elastic determinism."""
    return xxhash.xxh64(np.sort(np.asarray(ids, dtype=np.int64)).tobytes()).hexdigest()
