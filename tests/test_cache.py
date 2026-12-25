import numpy as np
import pytest

from phoenix.data.cache import CacheFullError, CorruptShardError, ShardCache
from phoenix.data.loader import TokenLoader
from phoenix.data.prep import prep_synthetic
from phoenix.data.shards import DatasetManifest


def loader(path, cache_dir, **kw):
    kw.setdefault("block_shards", 2)
    return TokenLoader(path, seq_len=64, global_batch=24, seed=5, cache_dir=cache_dir, **kw)


def test_cache_never_exceeds_limit(small_dataset, tmp_path):
    m = DatasetManifest.load(small_dataset)
    shard = max(s.nbytes for s in m.shards)
    limit = 4 * shard  # floor for block_shards=2, prefetch_blocks=1
    ld = loader(small_dataset, tmp_path / "c", cache_limit_bytes=limit)
    for _ in range(3 * ld.num_samples // 24):  # three epochs: lots of evictions
        ld.next_batch()
        assert ld.cache is not None
        assert ld.cache.used_bytes() <= limit
        assert ld.cache.on_disk_bytes() <= limit
    ld.close()
    st = ld.cache.stats
    assert st.peak_bytes <= limit and st.evictions > 0
    assert not list((tmp_path / "c").rglob("*.part"))


def test_limit_below_floor_is_rejected(small_dataset, tmp_path):
    m = DatasetManifest.load(small_dataset)
    shard = max(s.nbytes for s in m.shards)
    with pytest.raises(ValueError, match="floor"):
        loader(small_dataset, tmp_path / "c", cache_limit_bytes=4 * shard - 1)


def test_prefetch_turns_misses_into_hits(small_dataset, tmp_path):
    rates = {}
    for pf in (0, 1):
        ld = loader(small_dataset, tmp_path / f"c{pf}", prefetch_blocks=pf)
        for _ in range(2 * ld.num_samples // 24):
            ld.next_batch()
        ld.close()
        assert ld.cache is not None
        rates[pf] = ld.cache.stats
    assert rates[0].misses > rates[1].misses
    assert rates[1].hit_rate > rates[0].hit_rate


def test_restart_adopts_complete_shards_and_drops_partials(small_dataset, tmp_path):
    ld = loader(small_dataset, tmp_path / "c")
    ld.next_batch()
    ld.close()
    rank_dir = next((tmp_path / "c").iterdir()) / "rank0"
    (rank_dir / "shard_00009.bin.part").write_bytes(b"junk")
    (rank_dir / "shard_00003.bin").write_bytes(b"truncated")  # wrong size: dropped
    ld2 = loader(small_dataset, tmp_path / "c")
    ld2.close()
    assert not (rank_dir / "shard_00009.bin.part").exists()
    assert not (rank_dir / "shard_00003.bin").exists()
    ld2 = loader(small_dataset, tmp_path / "c")
    ld2.next_batch()
    ld2.close()
    assert ld2.cache is not None and ld2.cache.stats.hits > 0


def test_corrupt_source_shard_is_rejected_and_not_cached(tmp_path):
    src = tmp_path / "src"
    prep_synthetic(src, 20_000, 512, shard_tokens=4096)
    p = src / "shard_00001.bin"
    data = bytearray(p.read_bytes())
    data[10] ^= 0x01
    p.write_bytes(bytes(data))
    m = DatasetManifest.load(src)
    cache = ShardCache(m, src, tmp_path / "c", limit_bytes=10**7, prefetch=False)
    cache.get(0)
    with pytest.raises(CorruptShardError):
        cache.get(1)
    assert not (tmp_path / "c" / "shard_00001.bin").exists()
    assert not list((tmp_path / "c").glob("*.part"))
    assert cache.used_bytes() == m.shards[0].nbytes
    cache.close()


def test_shard_larger_than_limit(tmp_path):
    src = tmp_path / "src"
    prep_synthetic(src, 20_000, 512, shard_tokens=4096)
    m = DatasetManifest.load(src)
    cache = ShardCache(m, src, tmp_path / "c", limit_bytes=100, prefetch=False)
    with pytest.raises(CacheFullError):
        cache.get(0)
    cache.close()


def test_get_while_prefetch_in_flight_returns_right_bytes(small_dataset, tmp_path):
    m = DatasetManifest.load(small_dataset)
    cache = ShardCache(m, small_dataset, tmp_path / "c", limit_bytes=10**8)
    cache.prefetch(range(len(m.shards)))
    for i, s in enumerate(m.shards):
        got = np.asarray(cache.get(i))
        ref = np.fromfile(small_dataset / s.name, dtype=m.dtype)
        assert np.array_equal(got, ref)
    st = cache.stats
    assert st.hits + st.waits + st.misses == len(m.shards)
    assert st.misses == 0  # everything was already queued
    cache.close()


def test_two_ranks_use_separate_dirs_and_split_nothing_else(small_dataset, tmp_path):
    lds = [loader(small_dataset, tmp_path / "c", rank=r, world_size=2) for r in range(2)]
    for _ in range(30):
        batches = [ld.next_batch() for ld in lds]
        assert np.array_equal(batches[0].global_ids, batches[1].global_ids)
    for ld in lds:
        ld.close()
    (ns,) = list((tmp_path / "c").iterdir())
    assert ns.name == DatasetManifest.load(small_dataset).dataset_id
    assert sorted(p.name for p in ns.iterdir()) == ["rank0", "rank1"]


def test_reused_cache_dir_never_serves_another_datasets_shards(tmp_path):
    """Same shard names and sizes, different tokens: the cache must not mix them up."""
    a, b = tmp_path / "a", tmp_path / "b"
    prep_synthetic(a, 60_000, 512, seed=1, shard_tokens=8192)
    prep_synthetic(b, 60_000, 512, seed=2, shard_tokens=8192)
    ma, mb = DatasetManifest.load(a), DatasetManifest.load(b)
    # All full shards collide on (name, size); only the ragged last shard differs.
    same = [(s.name, s.nbytes) for s in ma.shards[:-1]]
    assert same == [(s.name, s.nbytes) for s in mb.shards[:-1]] and len(same) >= 6
    assert ma.dataset_id != mb.dataset_id
    cache = tmp_path / "shared-cache"
    la = loader(a, cache, prefetch_blocks=8)
    for _ in range(20):
        la.next_batch()
    la.close()
    lb = loader(b, cache)
    direct = loader(b, None)
    for _ in range(20):
        x, ref = lb.next_batch(), direct.next_batch()
        assert np.array_equal(x.inputs.numpy(), ref.inputs.numpy())
    lb.close()


def test_hit_rate_counts_shard_loads_not_reads(small_dataset, tmp_path):
    m = DatasetManifest.load(small_dataset)
    cache = ShardCache(m, small_dataset, tmp_path / "c", limit_bytes=10**8, prefetch=False)
    for _ in range(5):
        cache.get(0)
    st = cache.stats
    assert (st.misses, st.hits, st.reuses) == (1, 0, 4)
    assert st.hit_rate == 0.0
    cache.close()


@pytest.mark.parametrize("seed", [5, 7, 1234])
def test_after_the_cold_start_every_shard_load_is_prefetched(small_dataset, tmp_path, seed):
    """Regression: prefetching block b+1 must not evict block b's shards (POSTMORTEM)."""
    ld = TokenLoader(
        small_dataset,
        seq_len=64,
        global_batch=24,
        seed=seed,
        block_shards=2,
        cache_dir=tmp_path / "c",
    )  # limit = floor
    ld.next_batch()
    assert ld.cache is not None
    cold = ld.cache.stats.misses
    assert cold <= 4  # first batch: one block, or two if it straddles
    for _ in range(3 * ld.num_samples // 24):
        ld.next_batch()
    ld.close()
    st = ld.cache.stats
    assert st.misses == cold, st  # three epochs, dozens of block changes: no sync misses
    assert st.hits + st.waits >= 30, st
