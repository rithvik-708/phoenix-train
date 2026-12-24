"""Week-1 stand-in for the real loader: synthetic, deterministic, world-size independent.

Sample id i -> a token sequence that depends only on (seed, i). The global order and the
per-rank slicing follow docs/SPEC.md §3.3 exactly, so week 2 swaps in the real shard-backed
loader behind the same `global_batch_ids` / `rank_slice` interface.

Sequences come from a seeded sparse Markov chain over a small "active" vocabulary: each token
has `branching` possible successors. A small model learns this fast (unigram, then bigram),
so a falling loss is a meaningful convergence signal. Entropy floor = ln(branching).
"""

from __future__ import annotations

import numpy as np
import torch
import xxhash

_MIX = 0x9E3779B97F4A7C15


def _rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng([k & 0xFFFFFFFFFFFFFFFF for k in keys])


def epoch_order(seed: int, epoch: int, num_samples: int) -> np.ndarray:
    """Global permutation of sample ids for an epoch. Depends only on (seed, epoch, N)."""
    return _rng(seed, epoch, _MIX).permutation(num_samples)


def global_batch_ids(seed: int, step: int, global_batch: int, num_samples: int) -> np.ndarray:
    """Sample ids in global step `step`, in order. Same for every world size."""
    if num_samples % global_batch:
        raise ValueError("num_samples must be a multiple of global_batch (no ragged last batch)")
    steps_per_epoch = num_samples // global_batch
    epoch, s = divmod(step, steps_per_epoch)
    order = epoch_order(seed, epoch, num_samples)
    return order[s * global_batch : (s + 1) * global_batch]


def rank_slice(ids: np.ndarray, rank: int, world_size: int) -> np.ndarray:
    """Rank r of W takes positions [r*B/W, (r+1)*B/W)."""
    b = len(ids)
    if b % world_size:
        raise ValueError(f"global batch {b} not divisible by world size {world_size}")
    per = b // world_size
    return ids[rank * per : (rank + 1) * per]


def batch_hash(ids: np.ndarray) -> str:
    """xxhash64 of the sorted global sample ids: the proof hook for elastic determinism."""
    return xxhash.xxh64(np.sort(ids).astype(np.int64).tobytes()).hexdigest()


class SyntheticDataset:
    def __init__(
        self,
        seed: int,
        vocab_size: int,
        seq_len: int,
        num_samples: int = 24 * 1024,
        active_vocab: int = 512,
        branching: int = 4,
    ) -> None:
        self.seed = seed
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples
        g = _rng(seed, 0xDA7A)
        n = min(active_vocab, vocab_size)
        self.active = g.choice(vocab_size, size=n, replace=False)
        # successors[j] = indices (into self.active) that may follow active token j
        self.successors = g.integers(0, n, size=(n, branching))

    def sample(self, i: int) -> np.ndarray:
        """seq_len + 1 tokens (inputs and shifted targets) for sample id i."""
        g = _rng(self.seed, int(i), 1)
        n, k = self.successors.shape
        idx = np.empty(self.seq_len + 1, dtype=np.int64)
        idx[0] = g.integers(0, n)
        choices = g.integers(0, k, size=self.seq_len)
        for t in range(self.seq_len):
            idx[t + 1] = self.successors[idx[t], choices[t]]
        return self.active[idx].astype(np.int64)

    def tokens(self, ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        arr = np.stack([self.sample(i) for i in ids])
        t = torch.from_numpy(arr)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()
