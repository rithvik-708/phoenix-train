"""The DCP baseline checkpointer (E1/E4): it saves, commits atomically, and resumes the run.

Same shape as test_ckpt_resume: N steps straight vs. save at K, train on, hard-exit, resume in
new processes. At the same W the resumed losses must equal the straight run's bitwise (DCP
round-trips tensors exactly; loader, scheduler and RNG come from our manifest). At a new W the
data order is the same and the losses agree to fp32 reduction-order noise.
"""

import json
import os

import pytest
import torch
import torch.distributed as dist
from _dist import run_distributed, small_config

from phoenix.ckpt import format as fmt
from phoenix.train.trainer import Trainer, init_distributed, shutdown_distributed

pytestmark = pytest.mark.distributed
N, K, KILL = 9, 3, 5


def _cfg(data_path, mode):
    return small_config(data_path, ckpt={"every": K, "keep": 2, "mode": mode})


def _straight(rank, world, out_dir, data_path, mode):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path, mode), info)
    losses = tr.fit(N)
    if rank == 0:
        torch.save(losses, f"{out_dir}/straight.pt")
    tr.close()
    shutdown_distributed()


def _killed(rank, world, out_dir, data_path, mode):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path, mode), info, ckpt_dir=f"{out_dir}/ckpt")
    tr.fit(KILL)  # saves at step K, then trains past it
    tr.wait_checkpoint()
    dist.barrier()
    os._exit(0)


def _resumed(rank, world, out_dir, data_path, mode):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path, mode), info, ckpt_dir=f"{out_dir}/ckpt")
    res = tr.resume()
    assert res is not None and res.step == K and tr.step == K
    losses = tr.fit(N)
    if rank == 0:
        torch.save({"losses": losses, "saved_w": res.saved_world_size}, f"{out_dir}/resumed.pt")
    tr.close()
    shutdown_distributed()


@pytest.mark.parametrize(
    "w_save,w_load,mode",
    [(2, 2, "dcp"), (2, 2, "dcp_async"), (2, 2, "dcp_async_proc"), (2, 3, "dcp")],
)
def test_dcp_resume(tmp_path, small_dataset, w_save, w_load, mode):
    args = (str(tmp_path), str(small_dataset), mode)
    run_distributed(_straight, w_save, *args)
    run_distributed(_killed, w_save, *args)
    root = tmp_path / "ckpt"
    # step K committed (manifest present), nothing left in flight; KILL's save never started
    assert fmt.committed_steps(root) == [K]
    m = json.loads((root / fmt.step_dir_name(K) / fmt.MANIFEST).read_text())
    assert m["format"] == "phoenix-dcp" and m["dcp_mode"] == mode and len(m["rng"]) == w_save
    assert not [p for p in root.iterdir() if p.name.startswith(".inflight")]
    run_distributed(_resumed, w_load, *args)
    if mode == "dcp" and w_load == w_save:
        _chaos_verifier_checks_dcp_dirs(root)
    straight = torch.load(tmp_path / "straight.pt")
    got = torch.load(tmp_path / "resumed.pt")
    assert got["saved_w"] == w_save
    if w_load == w_save:
        assert got["losses"] == straight[K:], (got["losses"], straight[K:])
    else:
        torch.testing.assert_close(got["losses"], straight[K:], rtol=1e-4, atol=1e-4)


def _chaos_verifier_checks_dcp_dirs(root):
    """The chaos harness's end-of-run check understands DCP checkpoints (E4 runs DCP)."""
    from phoenix.chaos.run import verify_checkpoints

    res = verify_checkpoints(root)
    assert res and not any(res.values()), res
    d = root / fmt.step_dir_name(max(fmt.committed_steps(root)))
    data = sorted(p for p in d.iterdir() if p.suffix == ".distcp")[0]
    with open(data, "r+b") as f:
        f.truncate(data.stat().st_size // 2)
    assert verify_checkpoints(root)[d.name], "a truncated DCP data file must be reported"
