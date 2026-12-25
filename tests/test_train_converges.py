import pytest
import torch
import torch.distributed as dist
from _dist import run_distributed, small_config

from phoenix.train.trainer import Trainer, init_distributed

pytestmark = pytest.mark.distributed


def _worker(rank, world, out, data_path, cache_dir):
    cfg = small_config(data_path, data={"cache_dir": cache_dir}, lr=1e-2, total_steps=100)
    tr = Trainer(cfg, init_distributed(timeout_s=120))
    losses = tr.fit(100)
    stats = tr.data.cache.stats
    tr.close()
    if rank == 0:
        torch.save({"losses": losses, "hit_rate": stats.hit_rate}, out)
    dist.destroy_process_group()


def test_two_rank_run_converges_through_cached_loader(tmp_path, small_dataset):
    out = tmp_path / "losses.pt"
    run_distributed(_worker, 2, str(out), str(small_dataset), str(tmp_path / "cache"))
    res = torch.load(out)
    losses = res["losses"]
    (ns,) = list((tmp_path / "cache").iterdir())  # <dataset_id>/
    assert sorted(p.name for p in ns.iterdir()) == ["rank0", "rank1"]
    assert res["hit_rate"] > 0.5
    first, last = sum(losses[:3]) / 3, sum(losses[-3:]) / 3
    assert all(map(lambda x: x == x, losses)), "NaN loss"
    assert last < 0.7 * first, (first, last)
