"""bench/common.py: derived configs for the GPU runs (no torch, no processes)."""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from common import derive_config, merge  # noqa: E402

from phoenix.train.config import load_config


def test_merge_is_deep_and_does_not_mutate():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = merge(base, {"a": {"b": 9}, "e": 4})
    assert out == {"a": {"b": 9, "c": 2}, "d": 3, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_derived_config_keeps_the_model_and_hash(tmp_path):
    p = derive_config(
        "configs/1b.yaml",
        tmp_path / "1b.yaml",
        data={"path": "data/synth-gpt2"},
        ckpt={"mode": "dcp", "keep": 2},
    )
    raw = yaml.safe_load(Path(p).read_text())
    assert raw["data"]["path"] == "data/synth-gpt2" and raw["data"]["block_shards"] == 4
    a, b = load_config("configs/1b.yaml"), load_config(p)
    assert a.model == b.model and b.ckpt.mode == "dcp"
    # data path and ckpt mode are outside the identity: resume compatibility is unchanged
    assert a.config_hash() == b.config_hash()
