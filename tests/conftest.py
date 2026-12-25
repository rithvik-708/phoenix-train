import os

import pytest

# Keep the laptop safe: never touch the GPU, one OpenMP thread per rank.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

SMALL_VOCAB = 2048


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory):
    """~400k synthetic tokens in 13 shards of 32K tokens (64 KiB each)."""
    from phoenix.data.prep import prep_synthetic

    out = tmp_path_factory.mktemp("data") / "synthetic-small"
    prep_synthetic(out, tokens=400_000, vocab_size=SMALL_VOCAB, seed=3, shard_tokens=32_768)
    return out
