"""SPEC §4.2: save at W, load at W' for every (W, W') in {1,2,3,4}^2; reconstructed full tensors
equal the originals exactly (params and optimizer state).

Shapes chosen for the hard cases: dim0 = 2 (< W, so zero-row shards), 10 (uneven), 350
(uneven at W=3 and W=4), and AdamW's replicated 0-dim `step`.
"""

import json

import pytest
import torch
import torch.distributed as dist
from _dist import run_distributed

from phoenix.ckpt.checkpointer import Checkpointer
from phoenix.train.trainer import shutdown_distributed

pytestmark = pytest.mark.distributed
WORLDS = (1, 2, 3, 4)


def _build(seed, world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(8, 10), torch.nn.Linear(10, 2), torch.nn.Linear(2, 350))
    mesh = init_device_mesh("cpu", (world,))
    for layer in m:
        fully_shard(layer, mesh=mesh)
    fully_shard(m, mesh=mesh)
    return m, torch.optim.AdamW(m.parameters(), lr=1e-2, foreach=True)


def _full(model, opt):
    out = {}
    for n, p in model.named_parameters():
        out[f"model/{n}"] = p.full_tensor()
        for k, v in opt.state[p].items():
            out[f"optim/{n}/{k}"] = v.full_tensor() if hasattr(v, "full_tensor") else v.clone()
    return out


def _save(rank, world, root):
    dist.init_process_group("gloo")
    model, opt = _build(0, world)
    g = torch.Generator().manual_seed(rank)
    for _ in range(3):
        model(torch.randn(4, 8, generator=g)).square().mean().backward()
        opt.step()
        opt.zero_grad()
    ref = _full(model, opt)
    Checkpointer(f"{root}/w{world}", rank=rank, world_size=world).save(3, model, opt)
    if rank == 0:
        torch.save(ref, f"{root}/w{world}/ref.pt")
    shutdown_distributed()


def _load(rank, world, root):
    dist.init_process_group("gloo")
    stats = {}
    for saved_w in WORLDS:
        model, opt = _build(1, world)  # different init, empty optimizer state
        ck = Checkpointer(f"{root}/w{saved_w}", rank=rank, world_size=world, log=lambda m: None)
        res = ck.load(model, opt)
        assert res is not None and res.saved_world_size == saved_w
        ref = torch.load(f"{root}/w{saved_w}/ref.pt")
        got = _full(model, opt)  # collective
        assert got.keys() == ref.keys(), (saved_w, world)
        for k, v in ref.items():
            assert torch.equal(got[k], v), (saved_w, world, k)
        stats[saved_w] = [res.bytes_read, res.bytes_needed]
    with open(f"{root}/load_w{world}_rank{rank}.json", "w") as f:
        json.dump(stats, f)
    shutdown_distributed()


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    root = tmp_path_factory.mktemp("reshard")
    for w in WORLDS:
        run_distributed(_save, w, str(root))
    return root


@pytest.mark.parametrize("world", WORLDS)
def test_load_every_saved_world_size(saved, world):
    run_distributed(_load, world, str(saved))
    for rank in range(world):
        stats = json.loads((saved / f"load_w{world}_rank{rank}.json").read_text())
        for saved_w, (read, needed) in stats.items():
            assert read >= needed
            if int(saved_w) == world:
                assert read == needed  # same layout: exactly this rank's own chunks
