"""SPEC §4.1: bitwise resume at the same world size, in fresh processes.

Reference: N steps straight. Resumed: checkpoint at step K (mid-warmup, so the learning rate is
moving), keep training a few steps, hard-exit without cleanup, then start new processes that
resume from the checkpoint and train to N. Per-step losses and final parameters must be
bitwise identical.
"""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from _dist import run_distributed, small_config

from phoenix.ckpt.checkpointer import Checkpointer
from phoenix.train.trainer import Trainer, init_distributed

pytestmark = pytest.mark.distributed
N, K, KILL = 9, 3, 5  # warmup is 5 steps in small_config


def _cfg(data_path):
    return small_config(data_path, ckpt={"every": K, "keep": 2})


def _dump(tr, out_dir, losses, tag):
    full = {n: p.full_tensor() for n, p in tr.model.named_parameters()}  # collective
    opt = {
        f"{n}/{k}": (v.full_tensor() if hasattr(v, "full_tensor") else v)
        for n, p in tr.model.named_parameters()
        for k, v in tr.opt.state[p].items()
    }
    if tr.info.rank == 0:
        torch.save({"losses": losses, "params": full, "opt": opt}, f"{out_dir}/{tag}.pt")


def _straight(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info)
    losses = tr.fit(N)
    _dump(tr, out_dir, losses, "straight")
    tr.close()
    dist.destroy_process_group()


def _killed(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info, ckpt_dir=f"{out_dir}/ckpt")
    tr.fit(KILL)  # saves at step K, then trains past it
    dist.barrier()
    os._exit(0)  # no close(), no destroy: the state after K exists only in this process


def _resumed(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info, ckpt_dir=f"{out_dir}/ckpt")
    res = tr.resume()
    assert res is not None and res.step == K and tr.step == K
    losses = tr.fit(N)
    _dump(tr, out_dir, losses, "resumed")
    tr.close()
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3])
def test_bitwise_resume_same_world_size(tmp_path, small_dataset, world):
    run_distributed(_straight, world, str(tmp_path), str(small_dataset))
    run_distributed(_killed, world, str(tmp_path), str(small_dataset))
    m = json.loads((tmp_path / "ckpt" / "step_00000003" / "manifest.json").read_text())
    assert m["world_size"] == world and m["state"]["loader"]["samples_consumed"] == K * 24
    run_distributed(_resumed, world, str(tmp_path), str(small_dataset))

    ref = torch.load(tmp_path / "straight.pt")
    got = torch.load(tmp_path / "resumed.pt")
    assert len(got["losses"]) == N - K
    assert got["losses"] == ref["losses"][K:]  # exact float equality, step by step
    for name, p in ref["params"].items():
        assert torch.equal(got["params"][name], p), name
    assert ref["opt"].keys() == got["opt"].keys()
    for key, v in ref["opt"].items():
        assert torch.equal(got["opt"][key], v), key


# ----------------------------------------------------------------------------- zero-row shards


def _toy_roundtrip(rank, world, out_dir):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    info = init_distributed(timeout_s=120)
    mesh = init_device_mesh("cpu", (world,))

    def build(seed):
        torch.manual_seed(seed)
        # dim0 = 2 < W=3: rank 2 holds zero rows; dim0 = 10: uneven last shard.
        m = torch.nn.Sequential(torch.nn.Linear(8, 10), torch.nn.Linear(10, 2))
        fully_shard(m, mesh=mesh)
        return m, torch.optim.AdamW(m.parameters(), lr=1e-2, foreach=True)

    model, opt = build(0)
    model(torch.randn(4, 8)).sum().backward()
    opt.step()
    ck = Checkpointer(out_dir, rank=info.rank, world_size=world)
    ck.save(1, model, opt)
    m2, o2 = build(1)
    assert ck.load(m2, o2) is not None
    for (n, p), q in zip(model.named_parameters(), m2.parameters(), strict=True):
        assert torch.equal(p.to_local(), q.to_local()), n
        assert torch.equal(opt.state[p]["exp_avg"].to_local(), o2.state[q]["exp_avg"].to_local())
        assert torch.equal(opt.state[p]["step"], o2.state[q]["step"])
    dist.destroy_process_group()


def test_zero_row_and_uneven_shards_round_trip(tmp_path):
    run_distributed(_toy_roundtrip, 3, str(tmp_path))
    m = json.loads((tmp_path / "step_00000001" / "manifest.json").read_text())
    chunks = m["tensors"]["model/1.weight"]["chunks"]
    assert [c["local_shape"][0] for c in chunks] == [1, 1, 0]
    assert [c["global_offsets"][0] for c in chunks] == [0, 1, 2]
    assert chunks[2]["nbytes"] == 0
    assert [c["local_shape"][0] for c in m["tensors"]["model/0.weight"]["chunks"]] == [4, 4, 2]
    (step,) = m["tensors"]["optim/0.weight/step"]["chunks"]  # replicated: written once
    assert step["rank"] == 0


# ----------------------------------------------------------------------------- multi-rank fallback


def _fallback(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info, ckpt_dir=f"{out_dir}/ckpt")
    tr.fit(2 * K)  # commits step K and step 2K
    dist.barrier()
    if rank == 0:  # damage only rank 1's file of the newest checkpoint
        f = Path(f"{out_dir}/ckpt/step_{2 * K:08d}/rank1.bin")
        raw = bytearray(f.read_bytes())
        raw[100] ^= 0xFF
        f.write_bytes(bytes(raw))
    dist.barrier()
    tr2 = Trainer(_cfg(data_path), info, ckpt_dir=f"{out_dir}/ckpt")
    res = tr2.resume()
    assert res is not None and res.step == K and tr2.step == K, (rank, res)
    why = res.skipped[0]
    if rank == 0:
        assert "another rank failed" in why, why
    else:
        assert "checksum mismatch" in why, why
    tr.close()
    tr2.close()
    dist.destroy_process_group()


def test_one_rank_corrupt_all_ranks_fall_back_together(tmp_path, small_dataset):
    run_distributed(_fallback, 2, str(tmp_path), str(small_dataset))
