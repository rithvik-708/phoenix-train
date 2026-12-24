import pytest

from phoenix.train.config import TrainConfig, load_config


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
    from phoenix.train.config import from_dict

    with pytest.raises(ValueError, match="unknown"):
        from_dict({"train": {"learning_rate": 1.0}})
