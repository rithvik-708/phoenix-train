"""Async checkpointing across ranks: one rank's writer dies, nobody commits, nobody hangs.

Rank 1's writer is killed before its record exists (a record that does exist is a complete,
durable rank file, and rank 0 may legitimately commit with it), or rank 0's writer is killed
before the manifest. Either way that save is abandoned on every rank, the previous one is what
loads, and the next save commits with a respawned writer.
"""

import pytest
import torch
from _dist import run_distributed

from phoenix.ckpt import format as fmt
from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.train.trainer import init_distributed, shutdown_distributed

pytestmark = pytest.mark.distributed

FAULTS = [  # (rank whose writer dies, fault)
    (1, {"kill_at_byte": 0}),
    (1, {"kill_at_byte": 300}),
    (1, {"kill_at": "after_rank_file"}),
    (0, {"kill_at": "before_manifest"}),
    (0, {"kill_at": "after_manifest"}),
]


def _locals(model, opt):
    out = {n: p.to_local().clone() for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        for k, v in opt.state[p].items():
            out[f"{n}/{k}"] = (v.to_local() if hasattr(v, "to_local") else v).clone()
    return out


def _writer_kills(rank, world, out_dir):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    info = init_distributed(timeout_s=120)
    mesh = init_device_mesh("cpu", (world,))

    def build(seed):
        torch.manual_seed(seed)
        m = torch.nn.Sequential(torch.nn.Linear(8, 10), torch.nn.Linear(10, 2))
        fully_shard(m, mesh=mesh)
        return m, torch.optim.AdamW(m.parameters(), lr=1e-2)

    def train(m, o):
        m(torch.randn(4, 8)).sum().backward()
        o.step()
        o.zero_grad()

    plan: dict[int, dict] = {}  # seq -> fault, on this rank
    model, opt = build(0)
    ck = AsyncCheckpointer(
        out_dir, rank=info.rank, world_size=world, writer_fault=plan.get, log=lambda m: None
    )
    step = 1
    train(model, opt)
    ck.save(step, model, opt)
    assert ck.wait()["status"] in ("written", "committed")
    good = (step, _locals(model, opt))
    for fault_rank, fault in FAULTS:
        step += 1
        train(model, opt)
        if rank == fault_rank:
            plan[ck._seq + 1] = fault
        ck.save(step, model, opt)
        res = ck.wait(timeout=60)
        assert res is not None, "a rank hung waiting for an abandoned save"
        if rank == fault_rank:
            assert res["status"] == "writer_died", (fault, res)
        elif rank == 0:
            assert res["status"] == "abandoned", (fault, res)
        torch.distributed.barrier()
        assert fmt.committed_steps(ck.root)[0] == good[0], (fault, fmt.committed_steps(ck.root))

        m2, o2 = build(1)
        loaded = ck.load(m2, o2)
        assert loaded is not None and loaded.step == good[0]
        got = _locals(m2, o2)
        for k, v in good[1].items():
            assert torch.equal(got[k], v), (fault, k)

        step += 1  # the next save commits, with a new writer on the rank that lost one
        train(model, opt)
        ck.save(step, model, opt)
        assert ck.wait(timeout=60)["status"] in ("written", "committed")
        torch.distributed.barrier()
        assert fmt.committed_steps(ck.root)[0] == step
        good = (step, _locals(model, opt))
    ck.close()
    shutdown_distributed()


def test_one_writer_dies_the_save_is_abandoned_everywhere(tmp_path):
    run_distributed(_writer_kills, 2, str(tmp_path))
    names = [d.name for d in tmp_path.iterdir()]
    assert not [n for n in names if n.startswith(".")], names  # retention cleaned up


def _skip_mode(rank, world, out_dir):
    """backpressure="skip" at W=2: rank 0's writer is still busy, rank 1's may not be. Both
    ranks must make the same decision (an all-reduce), so both skip, and nothing is stranded."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    info = init_distributed(timeout_s=120)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 10), torch.nn.Linear(10, 2))
    fully_shard(model, mesh=init_device_mesh("cpu", (world,)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    slow = {"delay_s": 1.5} if rank == 0 else None
    ck = AsyncCheckpointer(
        out_dir,
        rank=info.rank,
        world_size=world,
        backpressure="skip",
        writer_fault=lambda seq: slow if seq == 1 else None,
        log=lambda m: None,
    )
    assert not ck.save(1, model, opt).skipped
    if rank == 1:
        ck.wait()  # rank 1 is idle when the next save is due; rank 0 is not
    st = ck.save(2, model, opt)
    assert st.skipped, rank
    ck.wait()
    torch.distributed.barrier()
    assert not ck.save(3, model, opt).skipped
    ck.wait()
    torch.distributed.barrier()
    assert fmt.committed_steps(ck.root) == [3, 1]
    ck.close()
    shutdown_distributed()


def test_skip_backpressure_is_agreed_by_all_ranks(tmp_path):
    run_distributed(_skip_mode, 2, str(tmp_path))
