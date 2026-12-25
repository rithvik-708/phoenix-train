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

from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.ckpt.checkpointer import Checkpointer
from phoenix.train.trainer import Trainer, init_distributed, shutdown_distributed

pytestmark = pytest.mark.distributed
N, K, KILL = 9, 3, 5  # warmup is 5 steps in small_config


def _cfg(data_path, mode="async"):
    """mode: "sync", "async", or "async-delayed" (async; _killed holds its writer back)."""
    ckpt_mode = "sync" if mode == "sync" else "async"
    return small_config(data_path, ckpt={"every": K, "keep": 2, "mode": ckpt_mode})


# Async with the writer held back: training runs past the save before a byte of it is written,
# so a snapshot that captured anything late (RNG, scheduler, loader, a live tensor instead of a
# copy) would resume from the wrong state.
DELAY_S = 2.0


def _dump(tr, out_dir, losses, tag):
    full = {n: p.full_tensor() for n, p in tr.model.named_parameters()}  # collective
    opt = {
        f"{n}/{k}": (v.full_tensor() if hasattr(v, "full_tensor") else v)
        for n, p in tr.model.named_parameters()
        for k, v in tr.opt.state[p].items()
    }
    if tr.info.rank == 0:
        torch.save({"losses": losses, "params": full, "opt": opt}, f"{out_dir}/{tag}.pt")


def _straight(rank, world, out_dir, data_path, mode):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path, mode), info)
    losses = tr.fit(N)
    _dump(tr, out_dir, losses, "straight")
    tr.close()
    shutdown_distributed()


def _killed(rank, world, out_dir, data_path, mode):
    info = init_distributed(timeout_s=120)
    delayed = mode == "async-delayed"
    fault = (lambda seq: {"delay_s": DELAY_S}) if delayed else None
    tr = Trainer(_cfg(data_path, mode), info, ckpt_dir=f"{out_dir}/ckpt", writer_fault=fault)
    tr.fit(KILL)  # saves at step K, then trains past it
    if delayed:  # the save of step K was still being written while steps K+1..KILL ran
        assert tr.ckpt.in_flight and tr.step == KILL
    tr.wait_checkpoint()
    dist.barrier()
    os._exit(0)  # no close(), no destroy: the state after K exists only in this process


def _resumed(rank, world, out_dir, data_path, mode):
    info = init_distributed(timeout_s=120)
    tr = Trainer(
        _cfg(data_path, "sync" if mode == "sync" else "async"), info, ckpt_dir=f"{out_dir}/ckpt"
    )
    res = tr.resume()
    assert res is not None and res.step == K and tr.step == K
    losses = tr.fit(N)
    _dump(tr, out_dir, losses, "resumed")
    tr.close()
    shutdown_distributed()


@pytest.mark.parametrize(
    "world,mode", [(2, "sync"), (3, "sync"), (2, "async-delayed"), (3, "async")]
)
def test_bitwise_resume_same_world_size(tmp_path, small_dataset, world, mode):
    args = (str(tmp_path), str(small_dataset), mode)
    run_distributed(_straight, world, *args)
    run_distributed(_killed, world, *args)
    m = json.loads((tmp_path / "ckpt" / "step_00000003" / "manifest.json").read_text())
    assert m["world_size"] == world and m["state"]["loader"]["samples_consumed"] == K * 24
    run_distributed(_resumed, world, *args)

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


def _toy_roundtrip(rank, world, out_dir, mode):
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
    cls = AsyncCheckpointer if mode == "async" else Checkpointer
    ck = cls(out_dir, rank=info.rank, world_size=world)
    ck.save(1, model, opt)  # async: load() below waits for this rank's save first
    m2, o2 = build(1)
    assert ck.load(m2, o2) is not None
    for (n, p), q in zip(model.named_parameters(), m2.parameters(), strict=True):
        assert torch.equal(p.to_local(), q.to_local()), n
        assert torch.equal(opt.state[p]["exp_avg"].to_local(), o2.state[q]["exp_avg"].to_local())
        assert torch.equal(opt.state[p]["step"], o2.state[q]["step"])
    if isinstance(ck, AsyncCheckpointer):
        ck.close()
    shutdown_distributed()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_zero_row_and_uneven_shards_round_trip(tmp_path, mode):
    run_distributed(_toy_roundtrip, 3, str(tmp_path), mode)
    m = json.loads((tmp_path / "step_00000001" / "manifest.json").read_text())
    chunks = m["tensors"]["model/1.weight"]["chunks"]
    assert [c["local_shape"][0] for c in chunks] == [1, 1, 0]
    assert [c["global_offsets"][0] for c in chunks] == [0, 1, 2]
    assert chunks[2]["nbytes"] == 0
    assert [c["local_shape"][0] for c in m["tensors"]["model/0.weight"]["chunks"]] == [4, 4, 2]
    # Replicated tensors (AdamW's scalar steps) are written once each, worst-fit. Counting
    # 4 KiB-aligned sharded chunks (params, exp_avg, exp_avg_sq): ranks 0 and 1 hold 12 (48 KiB),
    # rank 2 holds 6 (24 KiB), so all four 4 KiB scalars go to rank 2 (week 3 put them on rank 0).
    reps = [t["chunks"] for t in m["tensors"].values() if t["placement"] == "replicate"]
    assert all(len(c) == 1 for c in reps)
    assert [c[0]["rank"] for c in reps] == [2, 2, 2, 2]


# ----------------------------------------------------------------------------- multi-rank fallback


def _fallback(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info, ckpt_dir=f"{out_dir}/ckpt")
    tr.fit(2 * K)  # commits step K and step 2K
    tr.wait_checkpoint()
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
    shutdown_distributed()


def test_one_rank_corrupt_all_ranks_fall_back_together(tmp_path, small_dataset):
    run_distributed(_fallback, 2, str(tmp_path), str(small_dataset))
