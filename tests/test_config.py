import pytest

from phoenix.data.shards import DatasetManifest
from phoenix.train.config import TrainConfig, from_dict, load_config
from phoenix.train.trainer import Trainer


def test_tiny_loads_and_hash_is_stable():
    a, b = load_config("configs/tiny.yaml"), load_config("configs/tiny.yaml")
    assert a.config_hash() == b.config_hash()
    assert load_config("configs/tiny.yaml", lr=1e-3).config_hash() != a.config_hash()


@pytest.mark.parametrize("name", ["tiny", "125m", "1b", "3b"])
def test_all_configs_valid(name):
    load_config(f"configs/{name}.yaml")


def test_grad_accum_identical_tokens_at_every_world_size():
    t = TrainConfig(global_batch_seqs=24, micro_batch_seqs=2)
    for w in (1, 2, 3, 4):
        assert t.grad_accum(w) * w * t.micro_batch_seqs == 24


@pytest.mark.parametrize("gb,mb", [(16, 2), (20, 2), (24, 5)])
def test_rejects_batch_that_does_not_split_for_all_world_sizes(gb, mb):
    with pytest.raises(ValueError, match="divisible"):
        TrainConfig(global_batch_seqs=gb, micro_batch_seqs=mb)


def test_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown"):
        from_dict({"train": {"learning_rate": 1.0}})


def test_cache_settings_do_not_change_config_hash():
    base = {"data": {"path": "d", "block_shards": 4}}
    a = from_dict(base)
    b = from_dict({"data": {**base["data"], "cache_dir": "/x", "cache_limit_mb": 64.0}})
    c = from_dict({"data": {**base["data"], "block_shards": 2}})  # changes which data is read
    assert a.config_hash() == b.config_hash() != c.config_hash()


def test_trainer_rejects_dataset_with_larger_vocab(small_dataset):
    cfg = from_dict(
        {
            "model": {
                "vocab_size": 1024,
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 2,
                "n_kv_heads": 1,
                "ffn_hidden": 64,
                "max_seq_len": 64,
            },
            "train": {"seq_len": 64},
            "data": {"path": str(small_dataset)},
        }
    )
    manifest = DatasetManifest.load(small_dataset)  # vocab 2048 > 1024
    with pytest.raises(ValueError, match="vocab"):
        Trainer.check_vocab(cfg, manifest)


def test_checkpoint_cadence_is_not_part_of_the_hash():
    base = from_dict({"name": "x"})
    other = from_dict({"name": "x", "ckpt": {"every": 50, "keep": 5}})
    assert base.config_hash() == other.config_hash()
    assert other.ckpt.every == 50
    with pytest.raises(ValueError):
        from_dict({"name": "x", "ckpt": {"keep": 0}})


def test_dataset_location_is_not_part_of_the_hash():
    a = from_dict({"name": "x", "data": {"path": "data/a"}})
    b = from_dict({"name": "x", "data": {"path": "/mnt/nvme/a"}})
    assert a.config_hash() == b.config_hash()
    c = from_dict({"name": "x", "data": {"path": "data/a", "block_shards": 8}})
    assert a.config_hash() != c.config_hash()  # changes the order: part of the identity


def test_checkpoint_mode_settings_are_not_part_of_the_hash():
    """An async run resumes a sync checkpoint and vice versa: the format is the same."""
    base = from_dict({"name": "x"})
    for ckpt in (
        {"mode": "sync"},
        {"backpressure": "skip"},
        {"dedup": "rank0"},
        {"commit_timeout_s": 5.0},
        {"mode": "dcp"},
        {"mode": "dcp_async_proc"},
        {"pin": False, "side_stream": False, "plan_cache": False},  # E2 ablation switches
    ):
        assert from_dict({"name": "x", "ckpt": ckpt}).config_hash() == base.config_hash()
    for bad in ({"mode": "fast"}, {"backpressure": "drop"}, {"dedup": "none"}):
        with pytest.raises(ValueError):
            from_dict({"name": "x", "ckpt": bad})


def test_gpu_configs_shapes_and_param_counts():
    """The week-7 configs, checked on the meta device: no memory, safe on the laptop."""
    import torch

    from phoenix.train.model import Transformer, param_count

    expect = {"125m": (110e6, 140e6), "1b": (1.1e9, 1.25e9), "3b": (2.9e9, 3.3e9)}
    for name, (lo, hi) in expect.items():
        cfg = load_config(f"configs/{name}.yaml")
        with torch.device("meta"):
            n = param_count(Transformer(cfg.model))
        assert lo < n < hi, (name, n)
        for w in (1, 2, 3, 4):
            assert cfg.train.grad_accum(w) >= 1
