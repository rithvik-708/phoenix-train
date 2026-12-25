import numpy as np
import pytest

from phoenix.data.order import (
    GlobalOrder,
    batch_hash,
    feistel_permute,
    rank_slice,
    samples_in_shard,
    shuffled,
)

# Uneven shards, including an empty one; N = 1000 is not a multiple of B = 24.
SHARDS = [130, 70, 0, 200, 55, 145, 100, 300]
N = sum(SHARDS)
SEED = 11


@pytest.mark.parametrize("n", [1, 2, 3, 5, 17, 100, 1000, 4097, 65537])
def test_feistel_is_a_permutation(n):
    out = feistel_permute(np.arange(n), n, key=12345)
    assert sorted(out.tolist()) == list(range(n))


def test_feistel_depends_on_key():
    a = feistel_permute(np.arange(1000), 1000, key=1)
    b = feistel_permute(np.arange(1000), 1000, key=2)
    assert not np.array_equal(a, b)


def test_shuffled_is_a_permutation():
    assert sorted(shuffled(50, 7)) == list(range(50))
    assert shuffled(50, 7) != shuffled(50, 8)


def test_samples_in_shard_needs_seq_len_plus_one_tokens():
    assert samples_in_shard(129, 128) == 1
    assert samples_in_shard(128, 128) == 0
    assert samples_in_shard(257, 128) == 2


def test_each_epoch_is_a_true_permutation():
    o = GlobalOrder(SHARDS, SEED, block_shards=3)
    epochs = [o.ids_in_epoch(e, np.arange(N)) for e in range(4)]
    for ids in epochs:
        assert sorted(ids.tolist()) == list(range(N))
    assert not np.array_equal(epochs[0], epochs[1])


def test_stream_crosses_epochs_without_drops_or_duplicates():
    o = GlobalOrder(SHARDS, SEED, block_shards=3)
    b = 24
    stream = np.concatenate([o.ids_in_stream(s * b, b) for s in range(3 * N // b + 1)])
    for e in range(3):
        assert sorted(stream[e * N : (e + 1) * N].tolist()) == list(range(N))


def test_random_access_matches_sequential_stream():
    o = GlobalOrder(SHARDS, SEED, block_shards=3)
    full = o.ids_in_stream(0, 3 * N)
    rng = np.random.default_rng(0)
    for _ in range(200):
        start = int(rng.integers(0, 2 * N))
        count = int(rng.integers(1, N))
        assert np.array_equal(o.ids_in_stream(start, count), full[start : start + count])


def test_blocks_are_cache_friendly():
    """Positions in block b only touch the shards of block b."""
    o = GlobalOrder(SHARDS, SEED, block_shards=3)
    for epoch in range(2):
        for pos in range(0, N, 7):
            b = o.block_of(epoch, pos)
            shard, _ = o.locate(o.ids_in_epoch(epoch, np.array([pos])))
            assert int(shard[0]) in o.block_shard_ids(epoch, b)


def test_seek_cost_does_not_depend_on_position_or_n():
    """1e12 samples: anything that materializes the permutation would run out of memory."""
    o = GlobalOrder([10**10] * 100, SEED, block_shards=4)
    n = o.num_samples
    ids = o.ids_in_stream(7 * n + n - 5, 10)  # straddles epochs 7 -> 8
    assert len(set(ids.tolist())) == 10
    assert ids.min() >= 0 and ids.max() < n


def test_golden_order():
    """The order is part of the checkpoint format: changing it breaks old resumes."""
    o = GlobalOrder(SHARDS, SEED, block_shards=3)
    assert o.ids_in_stream(0, 8).tolist() == GOLDEN_FIRST_8
    assert o.ids_in_stream(N - 4, 8).tolist() == GOLDEN_STRADDLE_8


# Pinned from order v1 (splitmix64 + 6-round Feistel). Pure integer math: no NumPy RNG involved.
GOLDEN_FIRST_8 = [396, 370, 0, 391, 311, 51, 58, 250]
GOLDEN_STRADDLE_8 = [190, 533, 139, 579, 295, 611, 374, 398]


@pytest.mark.parametrize("step", [0, 3, 41, 42, 99])
def test_step_samples_independent_of_world_size(step):
    o = GlobalOrder(SHARDS, SEED, block_shards=3)
    ids = o.ids_in_stream(step * 24, 24)
    ref = batch_hash(ids)
    for w in (1, 2, 3, 4):
        union = np.concatenate([rank_slice(ids, r, w) for r in range(w)])
        assert np.array_equal(union, ids)
        assert batch_hash(union) == ref


def test_batch_hash_is_order_insensitive_but_content_sensitive():
    ids = np.arange(24) * 3
    assert batch_hash(ids[::-1]) == batch_hash(ids)
    assert batch_hash(ids[:-1]) != batch_hash(ids)
