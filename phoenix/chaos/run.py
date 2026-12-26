"""Chaos run: train under phoenix-run while injecting faults, then check every recovery.

    python -m phoenix.chaos.run --config configs/tiny.yaml --nproc 4 --min-nproc 2 \
        --steps 2000 --ckpt-every 20 --duration-s 1800 --mtbf-s 150 --seed 0 \
        --out runs/chaos --report results/cpu-laptop/chaos.json

Faults arrive on a seeded Poisson schedule (phoenix.chaos.scenarios) for --duration-s; then
the run trains to --steps undisturbed. A fault due while the job is restarting waits until
every rank of the new attempt has finished a step: compounding failures are real, but each
fault here should test one recovery path.

Afterwards, from events.jsonl and metrics.jsonl:
  - each fault's recovery, judged against what must happen (scenarios.FAULTS);
  - batch hashes: every step any attempt computed read exactly the batch the uninterrupted
    run would (computed from the data order alone);
  - every checkpoint left on disk passes its checksums; no trainer or writer outlives the run;
  - goodput, lost work, restart time per phase, and the Young/Daly prediction
    (phoenix.chaos.goodput).
Exit code 0 only if all of that holds.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import signal
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

from phoenix.chaos import goodput
from phoenix.chaos.inject import Injector
from phoenix.chaos.scenarios import (
    FAULTS,
    RESTARTING,
    fixed_schedule,
    parse_kinds,
    poisson_schedule,
)
from phoenix.ckpt import format as fmt
from phoenix.fsutil import ENOSPC_FLAG_ENV
from phoenix.ft import events
from phoenix.ft.supervisor import Supervisor


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def read_metrics(path: Path) -> list[dict[str, Any]]:
    return events.read(path)  # same format: JSON lines, a torn last line skipped


def expected_hashes(config: str, steps: int) -> dict[int, str]:
    """batch_hash of every step 1..steps, from the data order alone (no training)."""
    from phoenix.data.order import GlobalOrder, batch_hash
    from phoenix.data.shards import DatasetManifest
    from phoenix.train.config import load_config

    cfg = load_config(config)
    assert cfg.data.path is not None
    man = DatasetManifest.load(Path(cfg.data.path))
    t = cfg.train
    order = GlobalOrder(man.shard_samples(t.seq_len), t.seed, cfg.data.block_shards)
    b = t.global_batch_seqs
    return {s: batch_hash(order.ids_in_stream((s - 1) * b, b)) for s in range(1, steps + 1)}


def _verify_dcp(d: Path) -> list[str]:
    """A DCP baseline checkpoint: its metadata parses and every file it names is there and
    long enough. DCP stores no checksums, so this is weaker than phoenix's check."""
    from torch.distributed.checkpoint import FileSystemReader

    md = FileSystemReader(str(d)).read_metadata()
    need: dict[str, int] = {}
    for info in (md.storage_data or {}).values():
        need[info.relative_path] = max(need.get(info.relative_path, 0), info.offset + info.length)
    probs = []
    for name, n in need.items():
        p = d / name
        if not p.exists():
            probs.append(f"{name}: missing")
        elif p.stat().st_size < n:
            probs.append(f"{name}: {p.stat().st_size} bytes, metadata needs {n}")
    return probs


def verify_checkpoints(root: Path) -> dict[str, list[str]]:
    """Checksum every chunk of every committed checkpoint. step dir -> problems."""
    out: dict[str, list[str]] = {}
    for step in fmt.committed_steps(root):
        d = root / fmt.step_dir_name(step)
        probs = []
        try:
            if json.loads((d / fmt.MANIFEST).read_text()).get("format") == "phoenix-dcp":
                probs += _verify_dcp(d)
                out[d.name] = probs
                continue
            m = fmt.read_manifest(d)
            for key, t in m["tensors"].items():
                for c in t["chunks"]:
                    with open(d / c["file"], "rb") as f:
                        f.seek(c["byte_offset"])
                        data = f.read(c["nbytes"])
                    if fmt.checksum(data) != c["checksum"]:
                        probs.append(f"{key} in {c['file']}: checksum mismatch")
        except Exception as e:
            probs.append(f"{type(e).__name__}: {e}")
        out[d.name] = probs
    return out


def survivors(events_path: Path) -> list[str]:
    """Trainer or writer processes started for this run (found by the PHOENIX_EVENTS path
    in their environment) that are still alive."""
    needle = f"{events.EVENTS_ENV}={events_path}".encode()
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if needle in (d / "environ").read_bytes().split(b"\0"):
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode()
                if "phoenix.train.trainer" in cmd or "phoenix.ckpt.writer" in cmd:
                    out.append(f"{d.name}: {cmd[:120]}")
        except OSError:
            continue
    return out


# ----------------------------------------------------------------------------- judging


def _after(evts: list[dict[str, Any]], t: float, name: str, **match: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in evts
        if e["event"] == name and e["t"] >= t and all(e.get(k) == v for k, v in match.items())
    ]


def judge(
    fault: dict[str, Any],
    nxt_t: float | None,
    evts: list[dict[str, Any]],
    hang_timeout_s: float,
    watchdog_interval_s: float,
) -> dict[str, Any]:
    """Did this fault's recovery do what must happen? ok: True / False / None (inconclusive:
    the next restarting fault came first). nxt_t: when the next fault that restarts the job
    was injected (one that doesn't, like a writer kill, can't hide this one's outcome)."""
    kind, t = fault["kind"], fault["t"]
    horizon = nxt_t if nxt_t is not None else float("inf")
    exits = [e for e in _after(evts, t, "exit") if e.get("returncode") != 0]
    exit_e = exits[0] if exits and exits[0]["t"] < horizon else None
    v: dict[str, Any] = {"kind": kind, "t": t}
    if kind in RESTARTING:
        if exit_e is None:
            return {**v, "ok": False, "why": "the attempt did not fail after the fault"}
        st = next((e for e in _after(evts, exit_e["t"], "startup")), None)
        if st is None:
            return {**v, "ok": False, "why": "no restart after the failure"}
        v |= {
            "exit_reason": exit_e.get("reason"),
            "latest_at_exit": exit_e.get("latest"),
            "resumed_step": st.get("resumed_step"),
            "world_size": [st.get("saved_world_size"), st.get("world_size")],
            "restart_s": st["t"] - exit_e["t"],
        }
        if kind == "hang":
            hd = [e for e in _after(evts, t, "hang_detected") if e["t"] <= exit_e["t"] + 1]
            if not hd:
                return {**v, "ok": False, "why": "no watchdog report"}
            v["detect_s"] = hd[0]["t"] - t
            limit = hang_timeout_s + 2 * watchdog_interval_s + 3.0  # + a starved CPU
            if v["detect_s"] > limit:
                return {**v, "ok": False, "why": f"detected after {v['detect_s']:.1f}s > {limit}"}
        if kind == "corrupt" and fault.get("step") == exit_e.get("latest"):
            bad = fmt.step_dir_name(fault["step"])
            fell_back = any(s.startswith(bad) for s in st.get("skipped", []))
            v["fell_back_from"] = fault["step"]
            if not fell_back or (st.get("resumed_step") or 0) >= fault["step"]:
                return {**v, "ok": False, "why": "corrupt checkpoint not skipped on load"}
            return {**v, "ok": True}
        if kind == "corrupt":
            v["note"] = "a newer checkpoint committed before the crash; corruption not loaded"
        if st.get("resumed_step") != exit_e.get("latest"):
            return {**v, "ok": False, "why": "did not resume from the newest committed step"}
        if kind == "lose_gpu" and st.get("world_size") != fault.get("new_world_size"):
            return {**v, "ok": False, "why": "world size did not change"}
        return {**v, "ok": True}

    # writer / diskfull: the job must keep running, the failed save must be reported, and a
    # later save must commit.
    if kind == "writer" and fault.get("mid_persist") is False:
        # The writer renamed its file just before the kill: that save could commit, and the
        # dead writer is replaced silently at the next save. All that must hold then is that
        # training carried on and later saves commit.
        v["note"] = "kill landed after the rank file was renamed"
        commit = next(iter(_after(evts, t, "ckpt_committed")), None)
        if commit is None or commit["t"] > horizon or (exit_e and exit_e["t"] < commit["t"]):
            return {**v, "ok": False if commit is None else None, "why": "no later commit"}
        return {**v, "ok": True}
    if kind == "writer":
        start, why_ok = t, "writer_died"
        fails = [e for e in _after(evts, t, "ckpt_failed") if e.get("status") == "writer_died"]
    else:
        end = next((e["t"] for e in _after(evts, t, "diskfull_end")), None)
        if end is None:
            return {**v, "ok": False, "why": "disk-full window never ended"}
        start, why_ok = end, "ENOSPC"
        fails = [
            e
            for e in _after(evts, t, "ckpt_failed")
            if e["t"] <= end + 5 and ("No space" in e.get("reason", ""))
        ]
    commits = _after(evts, start, "ckpt_committed")
    commit = next((c for c in commits if not fails or c["t"] > fails[0]["t"]), None)
    shown = [e for e in fails if commit is None or e["t"] < commit["t"]]
    v["failed_saves"] = [(e.get("src"), e.get("step"), e.get("status")) for e in shown[:4]]
    if not fails:
        return {**v, "ok": False, "why": f"no failed save reported ({why_ok})"}
    if commit is None or commit["t"] > horizon:
        return {**v, "ok": None, "why": "next fault arrived before a later save committed"}
    if exit_e is not None and exit_e["t"] < commit["t"]:
        return {**v, "ok": False, "why": "the job failed instead of carrying on"}
    v["next_commit_step"] = commit.get("step")
    return {**v, "ok": True}


# ----------------------------------------------------------------------------- driving


def wait_healthy(sup: Supervisor, metrics_path: Path, timeout_s: float) -> bool:
    """Every rank of the current attempt alive, and the attempt has logged a step."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not sup.done.is_set():
        if len(sup.live_pids()) == sup.world_size:
            recs = read_metrics(metrics_path)
            if recs and str(recs[-1]["attempt"]).split(".")[0] == str(sup.attempt):
                return True
        time.sleep(0.25)
    return False


def recent_step_s(metrics_path: Path) -> float:
    recs = read_metrics(metrics_path)[-20:]
    return statistics.median(r["step_time_ms"] for r in recs) / 1e3 if recs else 1.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--min-nproc", type=int, default=2)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--hang-timeout-s", type=float, default=10.0)
    ap.add_argument("--pg-timeout-s", type=float, default=120.0, help="process-group timeout")
    ap.add_argument("--faults", default="all", help=f"comma list of {sorted(FAULTS)} or all")
    ap.add_argument("--duration-s", type=float, default=1800.0, help="inject for this long")
    ap.add_argument("--mtbf-s", type=float, default=150.0)
    ap.add_argument("--start-s", type=float, default=20.0, help="no faults before this")
    ap.add_argument(
        "--fixed-gap-s",
        type=float,
        default=None,
        help="instead of Poisson: each kind once, in --faults order, this far apart",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hang-rank-first",
        type=int,
        default=0,
        help="the first hang stops this rank (-1: random); rank 0 is the hard case",
    )
    ap.add_argument(
        "--stop-after-s",
        type=float,
        default=None,
        help="E4: end the run at this wall time instead of at --steps (same window and fault "
        "times for every checkpoint interval and method compared)",
    )
    ap.add_argument("--max-failures", type=int, default=100)
    ap.add_argument(
        "--permanent-after",
        type=int,
        default=3,
        help="supervisor: drop to W-1 after this many failures in a row without a new "
        "checkpoint (benchmarks set it high so W changes only when a fault asks for it)",
    )
    ap.add_argument("--out", default="runs/chaos")
    ap.add_argument("--report", default=None, help="write the JSON report here too")
    ap.add_argument(
        "--oom-score-adj",
        type=int,
        default=1000,
        help="for this process and every process it starts: under memory pressure the kernel "
        "kills the chaos run before anything else on the machine (laptop safety; 0 to leave)",
    )
    args = ap.parse_args(argv)

    kinds = parse_kinds(args.faults)
    if args.oom_score_adj:
        try:  # raising it needs no privilege; children inherit it
            Path("/proc/self/oom_score_adj").write_text(str(args.oom_score_adj))
        except OSError as e:
            print(f"[chaos] could not set oom_score_adj: {e}", flush=True)
    if args.fixed_gap_s is not None:
        sched = fixed_schedule(kinds, args.fixed_gap_s, args.start_s)
    else:
        sched = poisson_schedule(args.seed, args.mtbf_s, args.duration_s, kinds, args.start_s)
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    flag = out / "ft" / "enospc"
    from phoenix.train.config import load_config

    cfg = load_config(args.config)
    trainer_args = [
        "--config", args.config,
        "--steps", str(args.steps),
        "--ckpt-every", str(args.ckpt_every),
        "--hang-timeout-s", str(args.hang_timeout_s),
        "--timeout-s", str(args.pg_timeout_s),
    ]  # fmt: skip
    sup = Supervisor(
        trainer_args,
        args.nproc,
        out,
        min_nproc=args.min_nproc,
        max_failures=args.max_failures,
        permanent_after=args.permanent_after,
        env={ENOSPC_FLAG_ENV: str(flag)},
    )
    inj = Injector(sup, flag, hang_rank=None if args.hang_rank_first < 0 else args.hang_rank_first)
    metrics_path = out / "metrics.jsonl"
    print(
        f"[chaos] {len(sched)} faults over {args.duration_s:.0f}s: "
        + " ".join(f"{f.at_s:.0f}s:{f.kind}" for f in sched),
        flush=True,
    )

    def on_signal(signum: int, frame: Any) -> None:  # don't orphan the job's processes
        inj.close()
        sup.stop()
        raise KeyboardInterrupt

    old_handlers = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    wall_start = time.time()
    th = threading.Thread(target=sup.run, name="supervisor", daemon=True)
    th.start()
    wall_end: float | None = None
    stopped_at_window = False  # --stop-after-s: the run lasted the whole window
    injected: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    for f in sched:
        while time.time() < wall_start + f.at_s and not sup.done.is_set():
            time.sleep(0.1)
        if sup.done.is_set():
            deferred.append({**f.to_dict(), "why": "training finished first"})
            continue
        if not wait_healthy(sup, metrics_path, timeout_s=600):
            deferred.append({**f.to_dict(), "why": "job never became healthy"})
            print(f"[chaos] {f.kind} dropped: the job never became healthy", flush=True)
            continue
        rng = random.Random(f.seed)
        every_s = args.ckpt_every * recent_step_s(metrics_path)
        try:
            if f.kind == "crash":
                rec = inj.crash(rng)
            elif f.kind == "hang":
                rec = inj.hang(rng)
            elif f.kind == "lose_gpu":
                rec = inj.lose_gpu(rng)
            elif f.kind == "corrupt":
                rec = inj.corrupt(rng)
            elif f.kind == "writer":
                rec = inj.writer(rng, timeout_s=3 * every_s + 30)
            else:
                # long enough that at least one save starts inside the window
                rec = inj.diskfull(rng, duration_s=1.5 * every_s + 2)
        except RuntimeError as e:
            deferred.append({**f.to_dict(), "why": f"could not inject: {e}"})
            print(f"[chaos] t+{time.time() - wall_start:6.0f}s {f.kind} not injected: {e}",
                  flush=True)  # fmt: skip
            continue
        injected.append({**rec, "scheduled_s": f.at_s})
        print(
            f"[chaos] t+{time.time() - wall_start:6.0f}s {f.kind}: "
            + json.dumps({k: rec.get(k) for k in ("rank", "step", "latest") if k in rec}),
            flush=True,
        )

    if args.stop_after_s is not None:
        while time.time() < wall_start + args.stop_after_s and not sup.done.is_set():
            time.sleep(0.1)
        if not sup.done.is_set():
            print(f"[chaos] t+{args.stop_after_s:.0f}s: stopping the run", flush=True)
            wall_end = time.time()  # the window ends here, not after the kill
            stopped_at_window = True
            sup.stop()
    sup.done.wait()
    inj.close()
    if args.stop_after_s is None or wall_end is None:
        wall_end = time.time()
    th.join()
    for sig, h in old_handlers.items():
        signal.signal(sig, h)

    evts = events.read(sup.events_path)
    metrics = read_metrics(metrics_path)
    expect = expected_hashes(args.config, args.steps)
    match = sum(expect.get(r["step"]) == r["batch_hash"] for r in metrics)
    final = goodput.final_records(metrics)
    verdicts = [
        judge(
            f,
            next((g["t"] for g in injected[i + 1 :] if g["kind"] in RESTARTING), None),
            evts,
            args.hang_timeout_s,
            cfg.ft.watchdog_interval_s,
        )
        for i, f in enumerate(injected)
    ]
    ckpts = verify_checkpoints(sup.ckpt_dir)
    alive = survivors(sup.events_path)
    acct = goodput.account(metrics, evts, wall_start, wall_end, args.ckpt_every)
    kinds_ok = {k: [v["ok"] for v in verdicts if v["kind"] == k] for k in kinds}
    phases: dict[str, list[float]] = {}
    for fl in acct["failures"]:
        for k, ms in fl["restart_ms"].items():
            if ms is not None:
                phases.setdefault(k, []).append(ms)
    checks = {
        # --stop-after-s: still running when the window ended (a run that gave up or
        # finished early covers a shorter wall and is not comparable)
        "finished": stopped_at_window
        if args.stop_after_s is not None
        else (sup.returncode == 0 and sorted(final) == list(range(1, args.steps + 1))),
        "every_fault_kind_recovered": all(any(x is True for x in v) for v in kinds_ok.values()),
        "no_failed_recovery": not any(v["ok"] is False for v in verdicts),
        "batch_hash_match": match == len(metrics),
        "checkpoints_verify": not any(p for p in ckpts.values()),
        "no_survivors": not alive,
    }
    report = {
        "host": {"cpu": cpu_model(), "python": platform.python_version()},
        "args": vars(args),
        "wall_start": wall_start,
        "schedule": [f.to_dict() for f in sched],
        "deferred": deferred,
        "faults": verdicts,
        "by_kind": kinds_ok,
        "batch_hash": {"records": len(metrics), "match": match},
        "checkpoints": ckpts,
        "survivors": alive,
        "restart_ms_median": {k: statistics.median(v) for k, v in phases.items()},
        "goodput": acct,
        "checks": checks,
        "ok": all(checks.values()),
    }
    text = json.dumps(report, indent=1, default=str)
    (out / "chaos_report.json").write_text(text)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n")
    print_summary(report)
    return 0 if report["ok"] else 1


def print_summary(r: dict[str, Any]) -> None:
    g = r["goodput"]
    print(f"[chaos] faults: {len(r['faults'])} injected, {len(r['deferred'])} deferred")
    for v in r["faults"]:
        mark = {True: "ok ", False: "FAIL", None: "?  "}[v["ok"]]
        extra = v.get("why") or v.get("note") or ""
        print(
            f"  {mark} {v['kind']:9s} t+{v['t'] - r['wall_start']:6.0f}s "
            f"resumed={v.get('resumed_step')} W={v.get('world_size')} {extra}"
        )
    print(
        f"[chaos] batch hashes {r['batch_hash']['match']}/{r['batch_hash']['records']}; "
        f"goodput {g['goodput']:.3f} (useful {g['useful_s']:.0f}s / wall {g['wall_s']:.0f}s; "
        f"lost {g['lost_s']:.0f}s, ckpt stall {g['ckpt_stall_s']:.1f}s, "
        f"downtime {g['downtime_s']:.0f}s over {g['restarts']} restarts)"
    )
    if "model" in g:
        m = g["model"]
        print(
            f"[chaos] Young/Daly: delta={m['delta_s'] * 1e3:.0f}ms MTBF={m['mtbf_s']:.0f}s "
            f"R={m['restart_s']:.1f}s T={m['interval_s']:.1f}s -> predicted "
            f"{m['spec_form']['goodput']:.3f} ({m['with_durable_lag']['goodput']:.3f} with "
            f"durable lag), T_opt={m['spec_form']['t_opt_s']:.1f}s"
        )
    print(
        "[chaos] restart phases (median ms): "
        + ", ".join(f"{k}={v:.0f}" for k, v in r["restart_ms_median"].items())
    )
    print(f"[chaos] checks: {r['checks']} -> {'PASS' if r['ok'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
