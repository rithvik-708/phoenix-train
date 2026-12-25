import numpy as np
import pytest
import torch

from phoenix.data.loader import TokenLoader
from phoenix.data.shards import DatasetManifest, open_shard

L, B, SEED = 64, 24, 5


def make(path, **kw):
    return TokenLoader(path, seq_len=L, global_batch=B, seed=SEED, block_shards=2, **kw)


def take(loader, steps):
    out = [loader.next_batch() for _ in range(steps)]
    return [b.global_ids for b in out], [b.inputs for b in out], [b.targets for b in out]


def test_windows_are_the_right_tokens(small_dataset):
    ld = make(small_dataset)
    m = DatasetManifest.load(small_dataset)
    b = ld.next_batch()
    shard, local = ld.order.locate(b.ids)
    for row in range(len(b.ids)):
        mm = open_shard(small_dataset / m.shards[int(shard[row])].name, m.dtype)
        start = int(local[row]) * L
        ref = torch.from_numpy(mm[start : start + L + 1].astype(np.int64))
        assert torch.equal(b.inputs[row], ref[:-1])
        assert torch.equal(b.targets[row], ref[1:])


def test_one_epoch_reads_every_sample_once(small_dataset):
    ld = make(small_dataset)
    n = ld.num_samples
    assert n % B != 0  # the interesting case: batches straddle epochs
    ids = np.concatenate([ld.next_batch().global_ids for _ in range(n // B + 1)])
    assert sorted(ids[:n].tolist()) == list(range(n))
    assert ld.state_dict()["epoch"] == 1


def test_resume_at_any_point_matches_uninterrupted(small_dataset):
    ref = make(small_dataset)
    n = ref.num_samples
    total = (2 * n) // B + 5  # past the end of epoch 1
    ref_ids, ref_x, _ = take(ref, total)
    rng = np.random.default_rng(0)
    for k in sorted({0, 1, n // B, n // B + 1, *rng.integers(2, total - 3, size=12).tolist()}):
        a = make(small_dataset)
        take(a, k)
        state = a.state_dict()
        b = make(small_dataset)
        b.load_state_dict(state)
        ids, x, _ = take(b, 3)
        for j in range(3):
            assert np.array_equal(ids[j], ref_ids[k + j]), k
            assert torch.equal(x[j], ref_x[k + j]), k


def test_state_is_two_integers_plus_validation(small_dataset):
    ld = make(small_dataset)
    take(ld, 7)
    st = ld.state_dict()
    assert st["epoch"] == 0 and st["samples_consumed"] == 7 * B
    assert set(st) == {"epoch", "samples_consumed", "version", "seed", "seq_len", "dataset_id"}


@pytest.mark.parametrize("key,value", [("seed", 99), ("seq_len", 32), ("dataset_id", "x")])
def test_state_from_a_different_stream_is_rejected(small_dataset, key, value):
    ld = make(small_dataset)
    st = {**ld.state_dict(), key: value}
    with pytest.raises(ValueError, match=key):
        make(small_dataset).load_state_dict(st)


def test_elastic_resume_across_world_sizes(small_dataset):
    """State saved at W=2 resumes at W=3; every rank reads its slice of the same global batch."""
    ref = make(small_dataset)
    ref_ids, ref_x, _ = take(ref, 20)
    w2 = [make(small_dataset, rank=r, world_size=2) for r in range(2)]
    for ld in w2:
        take(ld, 11)
    assert w2[0].state_dict() == w2[1].state_dict()
    w3 = [make(small_dataset, rank=r, world_size=3) for r in range(3)]
    for ld in w3:
        ld.load_state_dict(w2[0].state_dict())
    for step in range(11, 20):
        batches = [ld.next_batch() for ld in w3]
        assert all(np.array_equal(b.global_ids, ref_ids[step]) for b in batches)
        assert torch.equal(torch.cat([b.inputs for b in batches]), ref_x[step])
        assert len({b.hash for b in batches}) == 1


@pytest.mark.parametrize(
    "cache",
    [
        {"cache_limit_bytes": None, "prefetch_blocks": 1},  # floor limit
        {"cache_limit_bytes": None, "prefetch_blocks": 0},  # no prefetch
        {"cache_limit_bytes": 10**9, "prefetch_blocks": 3},  # effectively unlimited
    ],
)
def test_stream_does_not_depend_on_caching(small_dataset, tmp_path, cache):
    direct_ids, direct_x, _ = take(make(small_dataset), 60)
    ld = make(small_dataset, cache_dir=tmp_path / "c", **cache)
    ids, x, _ = take(ld, 60)
    ld.close()
    assert all(np.array_equal(a, b) for a, b in zip(ids, direct_ids, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(x, direct_x, strict=True))


def test_micro_batches_split_the_rank_batch(small_dataset):
    b = make(small_dataset, rank=1, world_size=3).next_batch()
    mbs = b.micro_batches(2)
    assert len(mbs) == 4
    assert torch.equal(torch.cat([x for x, _ in mbs]), b.inputs)
    with pytest.raises(ValueError):
        b.micro_batches(3)
