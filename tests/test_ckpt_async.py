"""AsyncCheckpointer on one process: snapshot semantics, writer lifecycle, backpressure, layout."""

import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from test_ckpt_unit import _params, _step, _toy, _trained

from phoenix.ckpt import commit as cm
from phoenix.ckpt import format as fmt
from phoenix.ckpt.async_ckpt import AsyncCheckpointer
from phoenix.ckpt.checkpointer import Checkpointer
from phoenix.ckpt.state import REPLICATE, SHARD0, TensorEntry, assign_writers

QUIET = {"log": lambda m: None}


def _ck(root, **kw):
    return AsyncCheckpointer(root, **{**QUIET, **kw})


def _opt_state(model, opt):
    """Optimizer state by parameter name (opt.state's order depends on how it was filled)."""
    return {n: {k: v.clone() for k, v in opt.state[p].items()} for n, p in model.named_parameters()}


def test_round_trip_matches_sync_format(tmp_path):
    model, opt, sched = _trained(4)
    ck = _ck(tmp_path / "a")
    st = ck.save(4, model, opt, sched, state={"x": 1}, config_hash="h")
    assert st.persist_ms == 0.0 and st.path.name.startswith(cm.INFLIGHT_PREFIX)
    res = ck.wait()
    assert res is not None and res["status"] == "committed"
    ck.close()
    Checkpointer(tmp_path / "s", **QUIET).save(
        4, model, opt, sched, state={"x": 1}, config_hash="h"
    )
    a = fmt.read_manifest(tmp_path / "a" / "step_00000004")
    s = fmt.read_manifest(tmp_path / "s" / "step_00000004")
    for m in (a, s):
        m.pop("created_unix")
    assert a == s  # same chunks, offsets and checksums, byte for byte
    for name in ("rank0.bin",):
        assert (tmp_path / "a/step_00000004" / name).read_bytes() == (
            tmp_path / "s/step_00000004" / name
        ).read_bytes()

    m2, o2, s2 = _toy(seed=9)
    assert Checkpointer(tmp_path / "a", **QUIET).load(m2, o2, s2).step == 4
    for n, p in _params(model).items():
        assert torch.equal(p, dict(m2.named_parameters())[n])


def test_snapshot_is_a_copy_taken_at_save_time(tmp_path):
    """The writer is held back while training mutates params, optimizer state, scheduler, RNG
    and the caller's state dict: the checkpoint has the values from the moment save() ran."""
    model, opt, sched = _trained(3)
    want_params, want_opt = _params(model), _opt_state(model, opt)
    want_lr = opt.param_groups[0]["lr"]
    torch.manual_seed(1234)
    want_rng = torch.get_rng_state()
    caller_state = {"loader": {"samples_consumed": 3}}
    ck = _ck(tmp_path, writer_fault=lambda seq: {"delay_s": 0.5})
    ck.save(3, model, opt, sched, state=caller_state)
    for i in range(3, 6):  # in-place updates to every live tensor the snapshot came from
        _step(model, opt, sched, i)
    torch.rand(100)
    caller_state["loader"]["samples_consumed"] = 99
    assert ck.in_flight  # the writer has not started yet
    assert ck.wait()["status"] == "committed"
    ck.close()

    m2, o2, s2 = _toy(seed=9)
    res = Checkpointer(tmp_path, **QUIET).load(m2, o2, s2)
    assert res.step == 3 and res.state["loader"]["samples_consumed"] == 3
    for n, p in want_params.items():
        assert torch.equal(dict(m2.named_parameters())[n], p), n
    got_opt = _opt_state(m2, o2)
    for n, want in want_opt.items():
        for k, v in want.items():
            assert torch.equal(got_opt[n][k], v), (n, k)
    assert o2.param_groups[0]["lr"] == want_lr
    assert torch.equal(torch.get_rng_state(), want_rng)


def test_rng_state_is_from_the_snapshot(tmp_path):
    model, opt, sched = _trained(1)
    random.seed(5)
    np.random.seed(5)
    torch.manual_seed(5)
    want = (random.random(), float(np.random.rand()), float(torch.rand(())))
    random.seed(5)
    np.random.seed(5)
    torch.manual_seed(5)
    ck = _ck(tmp_path, writer_fault=lambda seq: {"delay_s": 0.3})
    ck.save(1, model, opt, sched)
    random.random(), np.random.rand(), torch.rand(10)  # advance every generator
    ck.close()
    Checkpointer(tmp_path, **QUIET).load(*_toy(seed=9))
    assert (random.random(), float(np.random.rand()), float(torch.rand(()))) == want


def test_steady_state_reuses_the_plan_and_the_writer(tmp_path):
    model, opt, sched = _trained(2)
    ck = _ck(tmp_path, keep=2)
    pids, plans = set(), 0
    orig = ck._make_plan

    def counting(entries):
        nonlocal plans
        plans += 1
        orig(entries)

    ck._make_plan = counting
    for s in range(3, 8):
        _step(model, opt, sched, s)
        ck.save(s, model, opt, sched)
        assert ck.wait()["status"] == "committed"
        pids.add(ck._writer.proc.pid)
    assert plans == 1 and len(pids) == 1
    assert fmt.committed_steps(tmp_path) == [7, 6]  # retention ran in the writer
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]
    ck.close()


def test_block_backpressure_waits_and_skip_skips(tmp_path):
    model, opt, sched = _trained(1)
    ck = _ck(tmp_path / "b", writer_fault=lambda seq: {"delay_s": 0.4} if seq == 1 else None)
    ck.save(1, model, opt, sched)
    st = ck.save(2, model, opt, sched)
    assert not st.skipped and st.wait_ms > 200  # waited for save 1 to finish
    assert ck.wait()["status"] == "committed"
    ck.close()
    assert fmt.committed_steps(tmp_path / "b") == [2, 1]

    ck = _ck(tmp_path / "s", backpressure="skip", writer_fault=lambda seq: {"delay_s": 0.4})
    ck.save(1, model, opt, sched)
    st = ck.save(2, model, opt, sched)
    assert st.skipped and st.wait_ms < 100
    ck.close()
    assert fmt.committed_steps(tmp_path / "s") == [1]


@pytest.mark.parametrize("fault", [{"kill_at_byte": 100}, {"kill_at": "before_manifest"}])
def test_dead_writer_is_reported_and_the_next_save_commits(tmp_path, fault):
    model, opt, sched = _trained(1)
    ck = _ck(tmp_path, writer_fault=lambda seq: fault if seq == 2 else None)
    ck.save(1, model, opt, sched)
    assert ck.wait()["status"] == "committed"
    first = ck._writer.proc.pid
    _step(model, opt, sched, 1)
    ck.save(2, model, opt, sched)
    res = ck.wait()
    assert res["status"] == "writer_died" and "17" in res["error"]
    assert fmt.committed_steps(tmp_path) == [1]
    _step(model, opt, sched, 2)
    ck.save(3, model, opt, sched)
    assert ck.wait()["status"] == "committed" and ck._writer.proc.pid != first
    assert fmt.committed_steps(tmp_path) == [3, 1]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # in-flight cleaned
    ck.close()


def test_close_stops_the_writer_and_leaves_nothing_in_dev_shm(tmp_path):
    before = set(os.listdir("/dev/shm"))
    model, opt, sched = _trained(1)
    ck = _ck(tmp_path)
    ck.save(1, model, opt, sched)
    proc = ck._writer.proc
    # The staging file was unlinked as soon as it was created.
    assert not [n for n in set(os.listdir("/dev/shm")) - before if n.startswith("phoenix")]
    ck.close()
    assert proc.returncode == 0 and fmt.committed_steps(tmp_path) == [1]


def test_writer_dies_with_its_trainer(tmp_path):
    """A trainer killed with SIGKILL takes its writer with it (PR_SET_PDEATHSIG), so an orphan
    never finishes a save the restarted run is redoing."""
    code = f"""
import os, sys, time
sys.path.insert(0, {os.path.dirname(__file__)!r})
from test_ckpt_unit import _trained
from phoenix.ckpt.async_ckpt import AsyncCheckpointer
m, o, s = _trained(1)
ck = AsyncCheckpointer({str(tmp_path)!r}, log=lambda m: None,
                       writer_fault=lambda seq: {{"delay_s": 30}})
ck.save(1, m, o, s)
print(ck._writer.proc.pid, flush=True)
time.sleep(60)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    writer_pid = int(p.stdout.readline())
    p.kill()
    p.wait()
    for _ in range(100):
        try:
            os.kill(writer_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(writer_pid, 9)
        pytest.fail("writer outlived its trainer")
    assert fmt.committed_steps(tmp_path) == []


def test_writer_never_imports_torch():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, phoenix.ckpt.writer; print('torch' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False"


def test_load_ignores_in_flight_dirs_and_retention_drops_stale_ones(tmp_path):
    model, opt, sched = _trained(1)
    ck = _ck(tmp_path)
    stale = tmp_path / cm.inflight_name("oldrun", 7, 9)
    stale.mkdir(parents=True)
    (stale / fmt.MANIFEST).write_text("{}")  # even with a manifest inside, never a candidate
    assert fmt.committed_steps(tmp_path) == []
    ck.save(1, model, opt, sched)
    assert ck.wait()["status"] == "committed"
    assert not stale.exists()
    ck.close()


# ----------------------------------------------------------------------------- dedup


def _e(key, shape, placement, dtype=torch.float32):
    t = torch.zeros(shape, dtype=dtype)
    return TensorEntry(key, t, list(shape), [0] * len(shape), placement, True)


def test_assign_writers_is_worst_fit_and_identical_on_every_rank():
    entries = [
        _e("big", (4096,), REPLICATE),  # 16 KiB
        _e("mid", (2048,), REPLICATE),  # 8 KiB
        _e("s1", (1,), REPLICATE),
        _e("s2", (1,), REPLICATE),
        _e("w", (8, 1024), SHARD0),  # rows 3,3,2 at W=3: 12 KiB, 12 KiB, 8 KiB
    ]
    owner = {}
    for r in range(3):
        for e in assign_writers(entries, r, 3, balanced=True):
            if e.placement == REPLICATE and e.write:
                assert e.key not in owner  # exactly one writer
                owner[e.key] = r
    # Loads in KiB, each chunk 4 KiB-aligned: start [12, 12, 8].
    # big (16) -> rank 2 [12, 12, 24]; mid (8) -> rank 0, lowest on a tie [20, 12, 24];
    # s1 (4) -> rank 1 [20, 16, 24]; s2 (4) -> rank 1 [20, 20, 24].
    assert owner == {"big": 2, "mid": 0, "s1": 1, "s2": 1}
    for r in range(3):
        rank0 = assign_writers(entries, r, 3, balanced=False)
        assert all(e.write == (e.placement == SHARD0 or r == 0) for e in rank0)


def test_manifest_records_balanced_writers(tmp_path):
    # One process saves as W=1, so everything lands on rank 0 either way; the multi-rank
    # layout is checked in test_ckpt_resume.py (zero-row test) and in the dedup table.
    model, opt, sched = _trained(1)
    ck = _ck(tmp_path)
    ck.save(1, model, opt, sched)
    ck.close()
    m = json.loads((tmp_path / "step_00000001" / fmt.MANIFEST).read_text())
    assert {c["rank"] for t in m["tensors"].values() for c in t["chunks"]} == {0}
