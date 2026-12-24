import pytest
import torch
import torch.distributed as dist
from _dist import run_distributed, small_config

from phoenix.train.trainer import Trainer, init_distributed

pytestmark = pytest.mark.distributed


def _worker(rank, world, out):
    tr = Trainer(small_config(lr=1e-2, total_steps=100), init_distributed(timeout_s=120))
    losses = tr.fit(100)
    if rank == 0:
        torch.save(losses, out)
    dist.destroy_process_group()


def test_two_rank_run_converges(tmp_path):
    out = tmp_path / "losses.pt"
    run_distributed(_worker, 2, str(out))
    losses = torch.load(out)
    first, last = sum(losses[:3]) / 3, sum(losses[-3:]) / 3
    assert all(map(lambda x: x == x, losses)), "NaN loss"
    assert last < 0.7 * first, (first, last)
