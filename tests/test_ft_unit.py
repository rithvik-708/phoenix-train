"""Fault tolerance and chaos: the parts that need no processes (schedules, the silence tracker,
the watchdog loop against a fake store, events, goodput accounting, the Young/Daly model)."""

from __future__ import annotations

import json
import math
import statistics

import pytest

from phoenix.chaos import goodput
from phoenix.chaos.run import judge
from phoenix.chaos.scenarios import FAULTS, fixed_schedule, parse_kinds, poisson_schedule
from phoenix.fsutil import ENOSPC_FLAG_ENV, check_disk_fault
from phoenix.ft import events
from phoenix.ft.heartbeat import Heartbeat, SilenceTracker, Watchdog, key
from phoenix.train.config import from_dict

# ----------------------------------------------------------------------------- schedules


def test_poisson_schedule_is_seeded_and_has_the_right_rate():
    kinds = list(FAULTS)
    a = poisson_schedule(7, mtbf_s=10, duration_s=50_000, kinds=kinds)
    assert a == poisson_schedule(7, mtbf_s=10, duration_s=50_000, kinds=kinds)
    assert a != poisson_schedule(8, mtbf_s=10, duration_s=50_000, kinds=kinds)
    gaps = [y.at_s - x.at_s for x, y in zip(a, a[1:], strict=False)]
    assert statistics.mean(gaps) == pytest.approx(10, rel=0.05)
    # exponential gaps: the standard deviation equals the mean
    assert statistics.stdev(gaps) == pytest.approx(10, rel=0.1)
    assert all(0 < f.at_s < 50_000 for f in a)


def test_poisson_schedule_deals_every_kind_once_per_round():
    kinds = list(FAULTS)
    s = poisson_schedule(3, mtbf_s=5, duration_s=2_000, kinds=kinds)
    n = len(kinds)
    for i in range(0, len(s) - n + 1, n):
        assert sorted(f.kind for f in s[i : i + n]) == sorted(kinds)


def test_fixed_schedule_and_kind_parsing():
    assert parse_kinds("all") == list(FAULTS)
    assert parse_kinds("crash, hang") == ["crash", "hang"]
    with pytest.raises(ValueError):
        parse_kinds("crash,meteor")
    s = fixed_schedule(["hang", "crash"], gap_s=5, start_s=10)
    assert [(f.at_s, f.kind) for f in s] == [(10, "hang"), (15, "crash")]


# ----------------------------------------------------------------------------- heartbeat


class FakeStore:
    def __init__(self) -> None:
        self.d: dict[str, bytes] = {}
        self.down = False

    def set(self, k: str, v: str) -> None:
        self.d[k] = v.encode()

    def check(self, keys: list[str]) -> bool:
        if self.down:
            raise RuntimeError("store unreachable")
        return all(k in self.d for k in keys)

    def multi_get(self, keys: list[str]) -> list[bytes]:
        if self.down:
            raise RuntimeError("store unreachable")
        return [self.d[k] for k in keys]


def test_silence_tracker_arms_only_after_every_rank_beat():
    tr = SilenceTracker(world_size=3, timeout_s=5)
    assert tr.update({0: "a"}, now=0) == []
    assert tr.update({0: "a", 1: "b"}, now=100) == []  # rank 2 never beat: not armed
    assert not tr.armed
    assert tr.update({0: "a", 1: "b", 2: "c"}, now=101) == [0]  # 0 silent since t=0
    tr2 = SilenceTracker(world_size=2, timeout_s=5)
    tr2.update({0: "s1", 1: "s1"}, now=0)
    assert tr2.update({0: "s2", 1: "s1"}, now=4) == []
    assert tr2.update({0: "s3", 1: "s1"}, now=5.5) == [1]


def test_silence_tracker_counts_an_unreachable_store_as_silence():
    tr = SilenceTracker(world_size=2, timeout_s=5)
    tr.update({0: "x", 1: "y"}, now=0)
    assert tr.update(None, now=3) == []
    assert tr.update(None, now=6) == [0, 1]


def test_watchdog_reports_a_rank_that_stops_beating():
    store = FakeStore()
    hb = [Heartbeat(store, "ns", r) for r in range(2)]
    for h in hb:
        h.beat(0)
    fired: list[tuple[list[int], dict]] = []
    wd = Watchdog(store, "ns", 0, 2, timeout_s=0.3, interval_s=0.05,
                  on_hang=lambda s, i: fired.append((s, i)))  # fmt: skip
    wd.start()
    import time

    for step in range(1, 6):  # both beat for a while: nothing fires
        hb[0].beat(step)
        hb[1].beat(step)
        time.sleep(0.05)
    assert not fired
    for step in range(6, 30):  # rank 1 stops
        hb[0].beat(step)
        time.sleep(0.05)
        if fired:
            break
    wd.join(timeout=2)
    assert fired and fired[0][0] == [1]
    assert fired[0][1][1]["step"] == 5
    assert json.loads(store.d[key("ns", 1)])["pid"] > 0


# ----------------------------------------------------------------------------- events, hooks


def test_events_roundtrip_and_torn_line(tmp_path):
    p = tmp_path / "events.jsonl"
    events.emit(p, "x", "a", n=1)
    events.emit(p, "y", "b")
    with open(p, "a") as f:
        f.write('{"t": 1, "src": "z", "eve')  # a SIGKILL mid-write
    got = events.read(p)
    assert [(e["src"], e["event"]) for e in got] == [("x", "a"), ("y", "b")]
    assert got[0]["n"] == 1 and got[0]["t"] > 0
    assert events.read(tmp_path / "missing.jsonl") == []
    assert events.emit(None, "x", "c")["event"] == "c"  # no path: returns, writes nothing


def test_attempt_id(monkeypatch):
    monkeypatch.setenv(events.ATTEMPT_ENV, "3")
    monkeypatch.delenv("TORCHELASTIC_RESTART_COUNT", raising=False)
    assert events.attempt_id() == "3"
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "2")
    assert events.attempt_id() == "3.2"
    start = events.process_start_time()
    import time

    assert start is None or 0 < time.time() - start < 24 * 3600


def test_disk_fault_hook(tmp_path, monkeypatch):
    flag = tmp_path / "enospc"
    monkeypatch.setenv(ENOSPC_FLAG_ENV, str(flag))
    check_disk_fault()  # flag absent: nothing
    flag.write_text("")
    with pytest.raises(OSError, match="No space left"):
        check_disk_fault()
    monkeypatch.delenv(ENOSPC_FLAG_ENV)
    check_disk_fault()


def test_ft_config_excluded_from_hash_and_validated():
    a = from_dict({"ft": {"hang_timeout_s": 10}})
    b = from_dict({})
    assert a.config_hash() == b.config_hash()
    with pytest.raises(ValueError):
        from_dict({"ft": {"hang_timeout_s": 1, "watchdog_interval_s": 1}})


# ----------------------------------------------------------------------------- goodput


def test_young_daly_matches_hand_numbers():
    m = goodput.young_daly(delta_s=2, mtbf_s=600, restart_s=30, interval_s=60)
    assert m["overhead_ckpt"] == pytest.approx(2 / 60)
    assert m["overhead_lost"] == pytest.approx(30 / 600)
    assert m["overhead_restart"] == pytest.approx(30 / 600)
    assert m["goodput"] == pytest.approx(1 - 2 / 60 - 0.05 - 0.05)
    assert m["t_opt_s"] == pytest.approx(math.sqrt(2 * 2 * 600))
    # T_opt is the optimum of the first-order model
    worse = [goodput.young_daly(2, 600, 30, t)["goodput"] for t in (20, 40, 60, 100)]
    assert all(m["goodput_at_t_opt"] >= w for w in worse)
    lagged = goodput.young_daly(2, 600, 30, 60, durable_s=3)
    assert lagged["overhead_lost"] == pytest.approx(33 / 600)


def _rec(step, t, attempt, ms=1000.0, ckpt=None):
    return {"step": step, "t": t, "attempt": attempt, "step_time_ms": ms,
            "ckpt_blocking_ms": ckpt, "batch_hash": f"h{step}"}  # fmt: skip


def _synthetic_run():
    """Attempt 0 runs steps 1..7 (1 s each from t=0; ckpt at 5), is killed at t=7.5; attempt
    1 starts, resumes from 5 and runs 6..10 from t=12 (its first step takes 2 s)."""
    metrics = [_rec(s, float(s), "0", ckpt=100.0 if s == 5 else None) for s in range(1, 8)]
    metrics += [_rec(6, 13.0, "1", ms=2000.0)]
    metrics += [_rec(s, 13.0 + (s - 6), "1") for s in range(7, 11)]
    evts = [
        {"t": 0.0, "event": "launch", "attempt": "0"},
        {"t": 0.0, "event": "startup", "attempt": "0", "resumed_step": None},
        {"t": 5.2, "event": "ckpt_committed", "attempt": "0", "step": 5, "durable_ms": 200.0},
        {"t": 7.5, "event": "fault", "kind": "crash", "attempt": "0"},
        {"t": 8.0, "event": "exit", "attempt": "0", "returncode": 1, "reason": "exit 1",
         "latest": 5},
        {"t": 8.1, "event": "launch", "attempt": "1"},
        {"t": 10.5, "event": "startup", "attempt": "1", "resumed_step": 5, "world_size": 2,
         "saved_world_size": 2, "phases_ms": {"spawn": 900.0, "import": 1200.0}},
        {"t": 17.0, "event": "exit", "attempt": "1", "returncode": 0},
    ]  # fmt: skip
    return metrics, evts


def test_goodput_accounting_on_a_synthetic_run():
    metrics, evts = _synthetic_run()
    final = goodput.final_records(metrics)
    assert sorted(final) == list(range(1, 11))
    assert final[6]["attempt"] == "1" and final[5]["attempt"] == "0"
    a = goodput.account(metrics, evts, wall_start=0.0, wall_end=17.0, ckpt_every=5)
    # useful: steps 1-5 (5 s) + 6 (2 s) + 7-10 (4 s); lost: steps 6, 7 of attempt 0
    assert a["useful_s"] == pytest.approx(11.0)
    assert a["lost_s"] == pytest.approx(2.0)
    assert a["goodput"] == pytest.approx(11 / 17)
    assert a["ckpt_stall_s"] == pytest.approx(0.1)
    assert a["downtime_s"] == pytest.approx(17 - 13 - 0.1)
    (f,) = a["failures"]
    assert f["fault"] == "crash" and f["resumed_step"] == 5 and f["last_step"] == 7
    assert f["lost_steps"] == 2 and f["lost_s"] == pytest.approx(2.0)
    # fault at 7.5 -> the next attempt's first step began at 13 - 2 = 11
    assert f["downtime_s"] == pytest.approx(3.5)
    assert f["restart_ms"]["detect"] == pytest.approx(500.0)
    assert f["restart_ms"]["warmup"] == pytest.approx(1000.0)  # 2 s first step vs 1 s steady
    m = a["model"]
    assert m["mtbf_s"] == pytest.approx(17.0) and m["delta_s"] == pytest.approx(0.1)
    assert m["interval_s"] == pytest.approx(5 * 1.0 + 0.1)
    assert m["measured_lost_per_failure_s"] == pytest.approx(2.0)


def test_judge_crash_and_writer_verdicts():
    _, evts = _synthetic_run()
    crash = next(e for e in evts if e["event"] == "fault")
    v = judge(crash, None, evts, hang_timeout_s=10, watchdog_interval_s=1)
    assert v["ok"] is True and v["resumed_step"] == 5
    # a crash that resumed from an older step than LATEST is a failure
    bad = [dict(e, resumed_step=0) if e["event"] == "startup" else e for e in evts]
    assert judge(crash, None, bad, 10, 1)["ok"] is False
    w = {"t": 1.0, "event": "fault", "kind": "writer"}
    writer_evts = [
        w,
        {"t": 2.0, "event": "ckpt_failed", "status": "writer_died", "step": 5, "src": "rank1"},
        {"t": 6.0, "event": "ckpt_committed", "step": 10},
    ]
    assert judge(w, None, writer_evts, 10, 1)["ok"] is True
    assert judge(w, 4.0, writer_evts, 10, 1)["ok"] is None  # next fault came first
    assert judge(w, None, writer_evts[:1] + writer_evts[2:], 10, 1)["ok"] is False


# ----------------------------------------------------------------------------- injector guards


def test_injector_refuses_what_it_cannot_check(tmp_path):
    import random

    from phoenix.chaos.inject import Injector
    from phoenix.ft.supervisor import Supervisor

    sup = Supervisor([], 1, tmp_path / "out", quiet=True)
    inj = Injector(sup, tmp_path / "enospc")
    with pytest.raises(RuntimeError, match="W=1"):  # no peer watchdog could see it
        inj.hang(random.Random(0))
    sup2 = Supervisor([], 3, tmp_path / "out2", min_nproc=2, quiet=True)
    with pytest.raises(RuntimeError, match="no live ranks"):
        Injector(sup2, tmp_path / "enospc").lose_gpu(random.Random(0))
    assert sup2._requested is None  # a failed injection must not change the next W
