"""E5: elastic determinism (SPEC §5). An uninterrupted run at W=--nproc vs. the same run
SIGKILLed after step --kill-at and resumed at W=--nproc-resume from its newest checkpoint.

  python bench/e5_elastic.py --config configs/125m.yaml --data data/synth-gpt2 \
      --nproc 4 --nproc-resume 2 --steps 300 --kill-at 170 --ckpt-every 50 \
      --out results/<env>/<run>/e5_125m

Reports the batch-hash match rate over every step (target 100%: the same data in the same
order whatever W) and the max |Δloss| (not bitwise across W: reduction order changes), and
keeps both loss curves for the overlay plot. Skips the run if <out>/e5.json exists.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from common import derive_config, env_info, write_json

from phoenix.chaos.run import survivors
from phoenix.ft import events


def torchrun(nproc: int, cfg: str, steps: int, out: Path, *extra: str) -> list[str]:
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={nproc}", "-m", "phoenix.train.trainer",
        "--config", cfg, "--steps", str(steps), "--out", str(out), *extra,
    ]  # fmt: skip


def last_records(path: Path) -> dict[int, dict]:
    """A resumed run re-logs the steps after its checkpoint: the last record per step wins."""
    d: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:  # a SIGKILL can tear the last line
            continue
        d[r["step"]] = r
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--nproc-resume", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--kill-at", type=int, default=170)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "e5.json").exists():
        print(f"[e5] {out}/e5.json exists; skipping")
        return 0
    cfg = derive_config(args.config, out / "config.yaml", data={"path": args.data})
    straight, killed = out / "straight", out / "killed"
    for d in (straight, killed):
        if d.exists():
            subprocess.call(["rm", "-rf", str(d)])

    print(f"[e5] uninterrupted run, W={args.nproc}", flush=True)
    with open(out / "straight.log", "w") as log:
        subprocess.check_call(
            torchrun(args.nproc, cfg, args.steps, straight, "--resume", "none"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    print(f"[e5] W={args.nproc}, ckpt every {args.ckpt_every}; SIGKILL after step "
          f"{args.kill_at}", flush=True)  # fmt: skip
    # torchrun starts every rank in its own session, so killing torchrun's process group
    # leaves the ranks running (they would keep training into the run being resumed). Ranks
    # write pidfiles (PHOENIX_PIDDIR) and carry PHOENIX_EVENTS in their environment: kill by
    # pid, then make sure nothing of this run is left, checkpoint writers included.
    piddir, evpath = out / "killed-pids", killed / "events.jsonl"
    env = {**os.environ, events.PIDDIR_ENV: str(piddir), events.EVENTS_ENV: str(evpath)}
    with open(out / "killed.log", "w") as log:
        p = subprocess.Popen(
            torchrun(args.nproc, cfg, args.steps, killed, "--ckpt-every", str(args.ckpt_every)),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        m = killed / "metrics.jsonl"
        while p.poll() is None:
            if m.exists() and len(m.read_text().splitlines()) >= args.kill_at:
                break
            time.sleep(0.2)
        for f in piddir.glob("rank*.pid"):
            with contextlib.suppress(ProcessLookupError, ValueError):
                os.kill(int(f.read_text().split()[0]), signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    deadline = time.monotonic() + 30
    while survivors(evpath) and time.monotonic() < deadline:
        time.sleep(0.2)
    left = survivors(evpath)
    if left:
        raise SystemExit(f"[e5] processes survived the kill: {left}")
    killed_after = max(last_records(m)) if m.exists() else 0

    print(f"[e5] resume at W={args.nproc_resume}", flush=True)
    with open(out / "resumed.log", "w") as log:
        subprocess.check_call(
            torchrun(args.nproc_resume, cfg, args.steps, killed, "--ckpt-every",
                     str(args.ckpt_every)),
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
    resumed_from = None
    for line in (out / "resumed.log").read_text().splitlines():
        if "[phoenix] resumed from" in line:
            resumed_from = int(line.split("(step ")[1].split(",")[0])

    for d in (straight, killed):
        subprocess.call(["rm", "-rf", str(d / "ckpt")])  # GBs; the metrics are what we keep
    a, b = last_records(straight / "metrics.jsonl"), last_records(m)
    steps = range(1, args.steps + 1)
    hashes = sum(a[s]["batch_hash"] == b[s]["batch_hash"] for s in steps)
    after = [s for s in steps if resumed_from is not None and s > resumed_from]
    dloss = [abs(a[s]["loss"] - b[s]["loss"]) for s in after]
    res = {
        "env": env_info(),
        "args": vars(args),
        "killed_after_step": killed_after,
        "resumed_from_step": resumed_from,
        "batch_hash_match": hashes,
        "steps": args.steps,
        "max_abs_dloss_after_resume": max(dloss) if dloss else None,
        "bitwise_equal_before_kill": sum(
            a[s]["loss"] == b[s]["loss"] for s in steps if s <= (resumed_from or 0)
        ),
        "loss_straight": [a[s]["loss"] for s in steps],
        "loss_resumed": [b[s]["loss"] for s in steps],
    }
    write_json(out / "e5.json", res)
    print(
        f"[e5] batch_hash {hashes}/{args.steps}; resumed from {resumed_from} "
        f"(killed after {killed_after}); max |dloss| {res['max_abs_dloss_after_resume']}",
        flush=True,
    )
    return 0 if hashes == args.steps else 1


if __name__ == "__main__":
    sys.exit(main())
