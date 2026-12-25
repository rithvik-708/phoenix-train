"""Goodput accounting from a run's metrics.jsonl and events.jsonl (pure functions).

    goodput = sum(time of steps that were not lost) / wall time          (spec 3.5)

A step is "not lost" in the attempt that computed it last: a failure throws away every step
after the checkpoint the next attempt resumes from, and those steps get computed again. So
over all step records, keep the last record of each step number; its step time is useful
work. Every other step record is lost work. Wall time minus computed time minus blocking
checkpoint time is downtime: detecting the failure, tearing down, and restarting.

The model it is compared with (Young/Daly, first order): checkpoint every T seconds of
compute, each blocking save costs delta, failures arrive with mean gap MTBF, and each costs
a restart R plus, on average, half an interval of recomputation:

    overhead ~= delta/T + T/(2 MTBF) + R/MTBF,     T_opt = sqrt(2 delta MTBF)

With async checkpoints a save becomes recoverable only once it commits, time-to-durable L
after the snapshot, so the expected recomputation is closer to T/2 + L. The report gives
both forms.
"""

from __future__ import annotations

import math
import statistics
from typing import Any


def young_daly(
    delta_s: float, mtbf_s: float, restart_s: float, interval_s: float, durable_s: float = 0.0
) -> dict[str, float]:
    """Expected goodput (1 - overhead) at checkpoint interval `interval_s`, and the optimum."""
    if min(mtbf_s, interval_s) <= 0:
        raise ValueError("mtbf_s and interval_s must be positive")
    overhead = delta_s / interval_s + (interval_s / 2 + durable_s) / mtbf_s + restart_s / mtbf_s
    t_opt = math.sqrt(2 * delta_s * mtbf_s)
    at_opt = (
        delta_s / t_opt + (t_opt / 2 + durable_s) / mtbf_s + restart_s / mtbf_s
        if t_opt > 0
        else (durable_s + restart_s) / mtbf_s
    )
    return {
        "goodput": 1 - overhead,
        "overhead_ckpt": delta_s / interval_s,
        "overhead_lost": (interval_s / 2 + durable_s) / mtbf_s,
        "overhead_restart": restart_s / mtbf_s,
        "t_opt_s": t_opt,
        "goodput_at_t_opt": 1 - at_opt,
    }


def _major(attempt: Any) -> str:
    return str(attempt).split(".")[0]


def final_records(metrics: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """step -> the record of the attempt that computed it last (the one that was kept)."""
    out: dict[int, dict[str, Any]] = {}
    for r in sorted(metrics, key=lambda r: r["t"]):
        out[r["step"]] = r
    return out


def failures(metrics: list[dict[str, Any]], evts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per failed attempt that was followed by another attempt: when it failed, the
    fault that caused it (the latest injected before the exit), what was lost and what the
    restart cost, phase by phase."""
    by_attempt: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(metrics, key=lambda r: r["t"]):
        by_attempt.setdefault(_major(r["attempt"]), []).append(r)
    startups = {_major(e["attempt"]): e for e in evts if e["event"] == "startup"}
    faults = [e for e in evts if e["event"] == "fault"]
    out = []
    for e in evts:
        if e["event"] != "exit" or e.get("returncode") == 0:
            continue
        a = _major(e["attempt"])
        nxt = str(int(a) + 1)
        recs, nrecs = by_attempt.get(a, []), by_attempt.get(nxt, [])
        st = startups.get(nxt)
        if st is None:
            continue  # the run ended (stopped, or gave up)
        fault = max((f for f in faults if f["t"] <= e["t"]), key=lambda f: f["t"], default=None)
        last_step = recs[-1]["step"] if recs else None
        resumed = st.get("resumed_step") or 0
        lost = [r for r in recs if r["step"] > resumed]
        steady = [r["step_time_ms"] for r in nrecs[1:11]]
        first = nrecs[0] if nrecs else None
        t_fail = fault["t"] if fault else (recs[-1]["t"] if recs else e["t"])
        phases = dict(st.get("phases_ms") or {})
        launch = next(
            (x for x in evts if x["event"] == "launch" and _major(x["attempt"]) == nxt), None
        )
        out.append(
            {
                "attempt": a,
                "fault": fault.get("kind") if fault else None,
                "t_fault": t_fail,
                "t_exit": e["t"],
                "reason": e.get("reason"),
                "last_step": last_step,
                "latest_at_exit": e.get("latest"),
                "resumed_step": resumed,
                "world_size": (st.get("saved_world_size"), st.get("world_size")),
                "skipped": st.get("skipped", []),
                "lost_steps": len(lost),
                "lost_s": sum(r["step_time_ms"] for r in lost) / 1e3,
                # fault -> first useful step of the next attempt, minus that step's compute
                "downtime_s": (first["t"] - first["step_time_ms"] / 1e3 - t_fail)
                if first
                else None,
                "restart_ms": {
                    "detect": (e["t"] - t_fail) * 1e3,
                    "relaunch": ((launch["t"] - e["t"]) * 1e3) if launch else None,
                    **phases,
                    "first_step": first["step_time_ms"] if first else None,
                    "warmup": (first["step_time_ms"] - statistics.median(steady))
                    if first and steady
                    else None,
                },
            }
        )
    return out


def account(
    metrics: list[dict[str, Any]],
    evts: list[dict[str, Any]],
    wall_start: float,
    wall_end: float,
    ckpt_every: int,
) -> dict[str, Any]:
    """The whole run: goodput, where the rest of the wall time went, and the Young/Daly
    prediction from this run's own delta, MTBF, R and T."""
    wall = wall_end - wall_start
    final = final_records(metrics)
    useful = sum(r["step_time_ms"] for r in final.values()) / 1e3
    computed = sum(r["step_time_ms"] for r in metrics) / 1e3
    stalls = [r["ckpt_blocking_ms"] for r in metrics if r.get("ckpt_blocking_ms") is not None]
    stall = sum(stalls) / 1e3
    fails = failures(metrics, evts)
    durable = [
        e["durable_ms"] for e in evts if e["event"] == "ckpt_committed" and "durable_ms" in e
    ]
    step_s = statistics.median(r["step_time_ms"] for r in metrics) / 1e3 if metrics else 0.0
    out: dict[str, Any] = {
        "wall_s": wall,
        "useful_s": useful,
        "goodput": useful / wall if wall > 0 else 0.0,
        "lost_s": computed - useful,
        "ckpt_stall_s": stall,
        "downtime_s": wall - computed - stall,
        "steps_final": len(final),
        "steps_computed": len(metrics),
        "restarts": len(fails),
        "median_step_s": step_s,
        "failures": fails,
    }
    if fails and stalls and step_s > 0:
        mtbf = wall / len(fails)
        downs = [f["downtime_s"] for f in fails if f["downtime_s"] is not None]
        restart = statistics.mean(downs) if downs else 0.0
        delta = statistics.mean(stalls) / 1e3
        interval = ckpt_every * step_s + delta
        out["model"] = {
            "delta_s": delta,
            "mtbf_s": mtbf,
            "restart_s": restart,
            "interval_s": interval,
            "durable_s": statistics.median(durable) / 1e3 if durable else 0.0,
            "spec_form": young_daly(delta, mtbf, restart, interval),
            "with_durable_lag": young_daly(
                delta,
                mtbf,
                restart,
                interval,
                statistics.median(durable) / 1e3 if durable else 0.0,
            ),
            "measured_lost_per_failure_s": statistics.mean(f["lost_s"] for f in fails),
            "model_lost_per_failure_s": interval / 2,
        }
    return out
