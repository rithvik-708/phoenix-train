"""SPEC §4.4: crash consistency as a property test, 200 random kill points during persist.

Each case kills the writer process (os._exit, as SIGKILL would) at a random point of an async
save: a random byte of the rank file, or one of the named points through record, manifest,
rename, LATEST and retention. A quarter of the cases re-save a step that is already committed.

The oracle is the commit protocol itself: the save is committed iff the writer got past the
directory rename. Then a loader must return exactly the tensors of the newest committed save,
never a partial one, and the same checkpointer's next save must commit.

Scope: process death. Power loss (unflushed page cache) is not simulated.
"""

import random

import pytest
import torch
from test_ckpt_unit import _params, _step, _toy, _trained

from phoenix.ckpt import commit as cm
from phoenix.ckpt import format as fmt
from phoenix.ckpt import writer as wr
from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.ckpt.checkpointer import Checkpointer

CASES = 200
QUIET = {"log": lambda m: None}


def _kill_point(rng: random.Random, file_bytes: int) -> dict:
    if rng.random() < 0.5:
        return {"kill_at_byte": rng.randint(0, file_bytes)}
    return {"kill_at": rng.choice(wr.POINTS)}


def _committed(fault: dict) -> bool:
    p = fault.get("kill_at")
    return p is not None and wr.POINTS.index(p) >= wr.POINTS.index(wr.COMMITTED_AFTER)


def _load(root):
    model, opt, sched = _toy(seed=99)
    res = Checkpointer(root, **QUIET).load(model, opt, sched)
    assert res is not None
    return res.step, _params(model)


@pytest.mark.parametrize("case", range(CASES))
def test_random_writer_kill_lands_on_latest_committed(tmp_path, case):
    rng = random.Random(case)
    resave = rng.random() < 0.25
    model, opt, sched = _trained(1)
    snaps = {}
    target = 20 if resave else 30
    fault: dict = {}
    ck = AsyncCheckpointer(
        tmp_path, keep=3, writer_fault=lambda seq: fault if seq == 3 else None, **QUIET
    )
    for i, step in enumerate((10, 20)):
        ck.save(step, model, opt, sched)
        assert ck.wait()["status"] == "committed"
        snaps[step] = _params(model)
        _step(model, opt, sched, i + 1)

    fault.update(_kill_point(rng, ck._plan["nbytes"]))
    ck.save(target, model, opt, sched)
    new = _params(model)
    res = ck.wait()
    assert res["status"] == "writer_died", (fault, res)

    if _committed(fault):
        want = (target, new)
    elif resave and fault.get("kill_at") == "before_rename":
        want = (10, snaps[10])  # old step 20 was moved aside, the new one not yet renamed
    else:
        want = (20, snaps[20])
    step, params = _load(tmp_path)
    assert step == want[0], (fault, resave)
    for n, p in want[1].items():
        assert torch.equal(params[n], p), (fault, n)
    for d in tmp_path.iterdir():  # a step_ directory is always a complete checkpoint
        if fmt.parse_step(d.name) is not None:
            fmt.read_manifest(d)

    # The same checkpointer recovers: a new writer, a committed save, the debris cleaned up.
    _step(model, opt, sched, 9)
    ck.save(40, model, opt, sched)
    assert ck.wait()["status"] == "committed"
    after = _params(model)
    ck.close()
    step, params = _load(tmp_path)
    assert step == 40 and all(torch.equal(params[n], p) for n, p in after.items())
    leftovers = [
        d.name
        for d in tmp_path.iterdir()
        if d.name.startswith((cm.INFLIGHT_PREFIX, fmt.REPLACED_PREFIX))
    ]
    assert not leftovers, (fault, leftovers)
