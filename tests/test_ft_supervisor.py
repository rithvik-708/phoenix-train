"""phoenix-run end to end, on real torchrun jobs (small model, gloo, W=2).

- A rank SIGKILLed mid-run: the supervisor relaunches, the job resumes from the newest
  committed checkpoint, and every step's loss equals the uninterrupted run's, bitwise.
- A SIGSTOPped rank 0 at W=3 (its own watchdog is frozen with it): the other two ranks'
  watchdogs fire together, kill each other and the stopped rank, and the report still lands.
  The job recovers.
- A job that keeps failing without progress: the supervisor drops W, down to --min-nproc.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from _dist import write_small_config

from phoenix.ft import events
from phoenix.ft.supervisor import Supervisor

pytestmark = pytest.mark.distributed

STEPS = 24


def _records(out: Path) -> dict[int, dict]:
    last: dict[int, dict] = {}
    for r in events.read(out / "metrics.jsonl"):
        last[r["step"]] = r  # the attempt that computed a step last is the one kept
    return last


def _wait_steps(out: Path, n: int, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if len(events.read(out / "metrics.jsonl")) >= n:
            return
        time.sleep(0.1)
    raise TimeoutError(f"run did not reach {n} steps")


def _run(tmp_path, small_dataset, name, fault=None, nproc=2, **sup_kw):
    cfg = write_small_config(tmp_path / f"{name}.yaml", small_dataset)
    out = tmp_path / name
    args = ["--config", cfg, "--steps", str(STEPS), "--ckpt-every", "4", "--hang-timeout-s", "4"]
    sup = Supervisor(args, nproc, out, quiet=True, **sup_kw)
    th = threading.Thread(target=sup.run, daemon=True)
    th.start()
    if fault is not None:
        fault(sup, out)
    th.join(timeout=300)
    assert sup.done.is_set(), "supervisor still running"
    return sup, out


@pytest.fixture(scope="module")
def straight(tmp_path_factory, small_dataset):
    sup, out = _run(tmp_path_factory.mktemp("straight"), small_dataset, "straight")
    assert sup.returncode == 0 and sup.attempt == 0
    return _records(out)


def _check_recovered(sup, out, straight, reason, bitwise=True):
    assert sup.returncode == 0
    ev = events.read(out / "events.jsonl")
    exits = [e for e in ev if e["event"] == "exit"]
    assert [e["reason"] for e in exits] == [reason, "ok"], exits
    startups = [e for e in ev if e["event"] == "startup"]
    assert startups[1]["resumed_step"] == exits[0]["latest"] is not None
    got = _records(out)
    assert sorted(got) == list(range(1, STEPS + 1))
    for s in got:
        assert got[s]["batch_hash"] == straight[s]["batch_hash"], s
        if bitwise:  # same W, deterministic
            assert got[s]["loss"] == straight[s]["loss"], s
        else:  # another W: reduction order differs
            assert abs(got[s]["loss"] - straight[s]["loss"]) < 1e-4, s
    assert not sup.live_pids()
    return ev


def test_rank_crash_recovers_bitwise(tmp_path, small_dataset, straight):
    def kill_rank1(sup, out):
        _wait_steps(out, 10)
        os.kill(sup.live_pids()[1], signal.SIGKILL)

    sup, out = _run(tmp_path, small_dataset, "crash", fault=kill_rank1)
    _check_recovered(sup, out, straight, reason="exit 1")


def test_stopped_rank0_is_detected_by_another_watchdog(tmp_path, small_dataset, straight):
    stopped_at: list[float] = []

    def stop_rank0(sup, out):
        _wait_steps(out, 10)
        stopped_at.append(time.time())
        os.kill(sup.live_pids()[0], signal.SIGSTOP)

    sup, out = _run(tmp_path, small_dataset, "hang", fault=stop_rank0, nproc=3)
    ev = _check_recovered(sup, out, straight, reason="hang", bitwise=False)
    reports = [e for e in ev if e["event"] == "hang_detected"]
    assert reports and {e["src"] for e in reports} <= {"rank1", "rank2"}
    assert all(0 in e["silent"] for e in reports)
    assert reports[0]["t"] - stopped_at[0] < 4 + 2 * 1.0 + 4  # timeout + two polls + slack


def test_permanent_failures_shrink_the_world(tmp_path):
    script = tmp_path / "always_fails.py"
    script.write_text("import sys\nsys.exit(3)\n")
    sup = Supervisor(
        [],
        3,
        tmp_path / "out",
        min_nproc=2,
        max_failures=5,
        permanent_after=2,
        quiet=True,
        entry=[str(script)],
    )
    assert sup.run() != 0
    ev = events.read(tmp_path / "out" / "events.jsonl")
    assert [e["world_size"] for e in ev if e["event"] == "launch"] == [3, 3, 2, 2, 2]
    (change,) = [e for e in ev if e["event"] == "world_size_change"]
    assert (change["old"], change["new"]) == (3, 2)
    assert ev[-1]["event"] == "give_up"
    json.dumps(ev)  # every event is plain JSON
