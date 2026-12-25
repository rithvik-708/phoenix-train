import json

import numpy as np
import pytest

from phoenix.data.prep import parse_count, prep_synthetic
from phoenix.data.shards import MANIFEST, DatasetManifest, open_shard, verify_dataset


def test_manifest_matches_files(small_dataset):
    m = DatasetManifest.load(small_dataset)
    assert m.dtype == "uint16" and m.vocab_size == 2048 and m.eos_id == 2047
    assert len(m.shards) == 13
    assert m.total_tokens == sum(s.ntokens for s in m.shards) >= 400_000
    assert all(s.ntokens == 32_768 for s in m.shards[:-1])
    assert verify_dataset(small_dataset) == []
    raw = json.loads((small_dataset / MANIFEST).read_text())
    assert raw["sample_counts"]["128"] == sum(m.shard_samples(128))
    assert raw["dataset_id"] == m.dataset_id


def test_doc_index_points_at_document_starts(small_dataset):
    m = DatasetManifest.load(small_dataset)
    for s in m.shards[:3]:
        toks = open_shard(small_dataset / s.name, m.dtype)
        starts = np.load(small_dataset / s.idx_name)
        assert len(starts) == s.ndocs > 0
        for st in starts[1:]:
            assert toks[int(st) - 1] == m.eos_id  # every document start follows an EOS
        assert np.count_nonzero(toks == m.eos_id) in (len(starts), len(starts) - 1, len(starts) + 1)


def test_prep_is_deterministic(tmp_path):
    a = prep_synthetic(tmp_path / "a", 50_000, 512, seed=1, shard_tokens=8192)
    b = prep_synthetic(tmp_path / "b", 50_000, 512, seed=1, shard_tokens=8192)
    c = prep_synthetic(tmp_path / "c", 50_000, 512, seed=2, shard_tokens=8192)
    assert a.dataset_id == b.dataset_id != c.dataset_id


def test_refuses_to_overwrite_and_ignores_incomplete(tmp_path):
    prep_synthetic(tmp_path / "d", 10_000, 512, shard_tokens=4096)
    with pytest.raises(FileExistsError):
        prep_synthetic(tmp_path / "d", 10_000, 512, shard_tokens=4096)
    (tmp_path / "half").mkdir()
    (tmp_path / "half" / "shard_00000.bin").write_bytes(b"\0" * 64)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        DatasetManifest.load(tmp_path / "half")


def test_verify_detects_corruption(tmp_path):
    prep_synthetic(tmp_path / "e", 20_000, 512, shard_tokens=4096)
    p = tmp_path / "e" / "shard_00002.bin"
    data = bytearray(p.read_bytes())
    data[100] ^= 0xFF
    p.write_bytes(bytes(data))
    assert verify_dataset(tmp_path / "e") == ["shard_00002.bin"]


def test_parse_count():
    assert parse_count("4M") == 4_000_000
    assert parse_count("0.5B") == 500_000_000
    assert parse_count("512K") == 512_000
    assert parse_count("1234") == 1234
