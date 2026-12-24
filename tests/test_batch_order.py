import numpy as np
import pytest

from phoenix.data.synthetic import (
    SyntheticDataset,
    batch_hash,
    epoch_order,
    global_batch_ids,
    rank_slice,
)

N, B, SEED = 240, 24, 7


def test_epoch_order_is_a_permutation():
    for epoch in range(3):
        order = epoch_order(SEED, epoch, N)
        assert sorted(order.tolist()) == list(range(N))
    assert not np.array_equal(epoch_order(SEED, 0, N), epoch_order(SEED, 1, N))


def test_one_epoch_covers_every_sample_once():
    ids = np.concatenate([global_batch_ids(SEED, s, B, N) for s in range(N // B)])
    assert sorted(ids.tolist()) == list(range(N))


@pytest.mark.parametrize("step", [0, 3, 9, 10, 25])
def test_step_samples_independent_of_world_size(step):
    ids = global_batch_ids(SEED, step, B, N)
    ref = batch_hash(ids)
    for w in (1, 2, 3, 4):
        parts = [rank_slice(ids, r, w) for r in range(w)]
        union = np.concatenate(parts)
        assert np.array_equal(union, ids)  # disjoint, ordered, complete
        assert batch_hash(union) == ref


def test_batch_hash_is_order_insensitive_but_content_sensitive():
    ids = global_batch_ids(SEED, 0, B, N)
    assert batch_hash(ids[::-1]) == batch_hash(ids)
    assert batch_hash(ids[:-1]) != batch_hash(ids)


def test_samples_are_deterministic_and_in_vocab():
    a = SyntheticDataset(SEED, vocab_size=1000, seq_len=32)
    b = SyntheticDataset(SEED, vocab_size=1000, seq_len=32)
    for i in (0, 5, 999):
        assert np.array_equal(a.sample(i), b.sample(i))
        assert a.sample(i).shape == (33,)
        assert a.sample(i).max() < 1000
    x, y = a.tokens(np.array([1, 2]))
    assert x.shape == y.shape == (2, 32)
    assert np.array_equal(x[:, 1:].numpy(), y[:, :-1].numpy())
