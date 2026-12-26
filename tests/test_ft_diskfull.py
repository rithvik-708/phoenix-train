"""A full disk during a save: the save fails on every rank, nothing hangs, nothing partial is
left to load or to hold space, and the next save after space returns commits.

Two ways to fill the disk:
  - injected: the chaos hook makes checkpoint data writes raise ENOSPC (phoenix.fsutil);
    runs anywhere;
  - real: a small tmpfs, filled with a filler file. Needs a mount, so it runs only when
    PHOENIX_TMPFS_CKPT names one (CI mounts a 64 MiB tmpfs with sudo; unprivileged user
    namespaces are blocked on the laptop).
"""

import os
from pathlib import Path

import pytest
import torch
from _dist import run_distributed

from phoenix.ckpt import format as fmt
from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.ckpt.checkpointer import Checkpointer
from phoenix.fsutil import ENOSPC_FLAG_ENV
from phoenix.train.trainer import init_distributed, shutdown_distributed

pytestmark = pytest.mark.distributed

TMPFS = os.environ.get("PHOENIX_TMPFS_CKPT")


def _build(world, seed, width=256):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    mesh = init_device_mesh("cpu", (world,))
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.Linear(width, 2))
    fully_shard(m, mesh=mesh)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    m(torch.randn(4, width)).sum().backward()
    opt.step()
    opt.zero_grad()
    return m, opt


def _leftovers(root: Path) -> list[str]:
    return sorted(
        p.name for p in root.iterdir() if p.name != fmt.LATEST and fmt.parse_step(p.name) is None
    )


def _save(ck, step, m, o):
    """-> (committed?, failure text) the same way for both checkpointers."""
    stats = ck.save(step, m, o)
    if isinstance(ck, AsyncCheckpointer):
        res = ck.wait(timeout=60)
        assert res is not None, "hung waiting for a save on a full disk"
        torch.distributed.barrier()
        return res["status"] in ("committed", "written"), res.get("error", res["status"])
    return stats.failed is None, stats.failed or ""


def _full_disk(rank, world, root, mode, how):
    init_distributed(timeout_s=120)
    root = Path(root)
    m, o = _build(world, 0)
    kw = {"rank": rank, "world_size": world, "log": lambda msg: None}
    ck = AsyncCheckpointer(root, **kw) if mode == "async" else Checkpointer(root, **kw)
    ok, _ = _save(ck, 1, m, o)
    assert ok and fmt.committed_steps(root) == [1]

    flag = root.parent / "enospc"
    filler = root / "filler"
    if how == "injected":
        os.environ[ENOSPC_FLAG_ENV] = str(flag)  # the async writer was started without it
        if mode == "async":
            ck._writer.stop()  # respawned at the next save, with the variable set
            ck._writer = None
        if rank == 0:
            flag.write_text("")
    elif rank == 0:  # real: fill the tmpfs, leaving less than one rank file
        st = os.statvfs(root)
        free = st.f_bavail * st.f_frsize
        with open(filler, "wb") as f:
            f.write(b"\0" * max(0, free - 64 * 1024))
    torch.distributed.barrier()

    ok, why = _save(ck, 2, m, o)
    if mode == "async" and rank != 0 and how == "real":
        pass  # a non-zero rank's own write may fit if rank 0 hit the wall first
    elif mode == "async":
        # Rank 0 may give up and remove the in-flight dir under a writer that has not
        # opened its file yet: that writer reports the save as abandoned.
        assert not ok and ("No space" in why or "abandoned" in why), why
    else:
        assert not ok and "No space" in why, why  # every rank reports it
    torch.distributed.barrier()
    if rank == 0:
        assert fmt.committed_steps(root) == [1]
        assert (root / fmt.LATEST).read_text().strip() == fmt.step_dir_name(1)
        # No partial step dir. An in-flight dir may come back: a writer that starts its save
        # after rank 0 gave up and removed the dir recreates it for its .failed marker. It
        # holds no data (every write failed) and the next commit's retention removes it.
        assert [x for x in _leftovers(root) if not x.startswith(".inflight-")] in ([], ["filler"])
        litter = sum(f.stat().st_size for f in root.glob(".inflight-*/*"))
        assert litter < 4096, litter
        flag.unlink(missing_ok=True)
        filler.unlink(missing_ok=True)
    torch.distributed.barrier()

    ok, why = _save(ck, 3, m, o)
    assert ok, why
    torch.distributed.barrier()
    if rank == 0:
        assert fmt.committed_steps(root)[0] == 3
        assert _leftovers(root) == [], _leftovers(root)  # retention swept the litter
    m2, o2 = _build(world, 1)
    assert ck.load(m2, o2).step == 3
    if isinstance(ck, AsyncCheckpointer):
        ck.close()
    os.environ.pop(ENOSPC_FLAG_ENV, None)
    shutdown_distributed()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_injected_full_disk(tmp_path, mode):
    run_distributed(_full_disk, 2, str(tmp_path / "ckpt"), mode, "injected")


@pytest.mark.skipif(not TMPFS, reason="set PHOENIX_TMPFS_CKPT to a small tmpfs mount")
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_real_full_tmpfs(mode):
    root = Path(TMPFS) / f"ckpt-{mode}"
    import shutil

    shutil.rmtree(root, ignore_errors=True)
    try:
        run_distributed(_full_disk, 2, str(root), mode, "real")
    finally:
        shutil.rmtree(root, ignore_errors=True)
        (Path(TMPFS) / "enospc").unlink(missing_ok=True)
