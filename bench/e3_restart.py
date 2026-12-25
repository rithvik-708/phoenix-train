"""E3: restart overhead R, phase by phase, same-W and resharded (SPEC §5).

  python bench/e3_restart.py --config configs/1b.yaml --data data/synth-gpt2 --nproc 4 \
      --out results/<env>/<run>/e3_1b

Drives the chaos harness (phoenix.chaos.run) with a fixed schedule: `--crashes` SIGKILLs of a
random rank at W=nproc (same-W restarts), then one lose_gpu (the supervisor relaunches at
W-1: a resharded restart), then `--crashes` more at W-1. Each fault waits for the job to be
healthy again first. The per-phase breakdown comes from the trainer's startup events
(spawn, import, rendezvous incl. NCCL init, build, ckpt read, reshard, data seek, first step).
Writes <out>/report.json (the harness's) and <out>/e3.json (the summary). Skips the run if
<out>/e3.json exists.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from common import derive_config, env_info, write_json


def summarize(report: dict, nproc: int) -> dict:
    fails = report["goodput"]["failures"]
    groups: dict[str, list[dict]] = {"same_w": [], "resharded": []}
    for f in fails:
        saved, now = f["world_size"]
        key = "same_w" if saved in (None, now) else "resharded"
        groups[key].append(f)
    out = {}
    for key, fs in groups.items():
        phases: dict[str, list[float]] = {}
        for f in fs:
            for k, ms in (f.get("restart_ms") or {}).items():
                if ms is not None:
                    phases.setdefault(k, []).append(ms)
        out[key] = {
            "n": len(fs),
            "world_sizes": [f["world_size"] for f in fs],
            "restart_ms_median": {k: statistics.median(v) for k, v in phases.items()},
            "downtime_s": [f.get("downtime_s") for f in fs],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="dataset dir (overrides data.path)")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--crashes", type=int, default=3, help="crashes before and after lose_gpu")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--gap-s", type=float, default=90.0, help="between faults")
    ap.add_argument("--start-s", type=float, default=60.0)
    ap.add_argument("--hang-timeout-s", type=float, default=300.0)
    ap.add_argument("--steps", type=int, default=100000, help="never reached: the run is timed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "e3.json").exists():
        print(f"[e3] {out}/e3.json exists; skipping")
        return 0
    cfg = derive_config(args.config, out / "config.yaml", data={"path": args.data})
    kinds = ["crash"] * args.crashes + ["lose_gpu"] + ["crash"] * args.crashes
    stop = args.start_s + len(kinds) * args.gap_s + args.gap_s
    cmd = [
        sys.executable, "-m", "phoenix.chaos.run",
        "--config", cfg,
        "--nproc", str(args.nproc),
        "--min-nproc", str(max(1, args.nproc - 1)),
        "--steps", str(args.steps),
        "--ckpt-every", str(args.ckpt_every),
        "--hang-timeout-s", str(args.hang_timeout_s),
        "--faults", ",".join(kinds),
        "--fixed-gap-s", str(args.gap_s),
        "--start-s", str(args.start_s),
        "--stop-after-s", str(stop),
        "--out", str(out / "run"),
        "--report", str(out / "report.json"),
        "--oom-score-adj", "0",
        "--permanent-after", "1000",  # W changes only when a fault asks for it
    ]  # fmt: skip
    print("[e3] " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    shutil.rmtree(out / "run" / "ckpt", ignore_errors=True)  # GBs; the report is what we keep
    report = json.loads((out / "report.json").read_text())
    summ = {
        "env": env_info(),
        "config": args.config,
        "args": vars(args),
        "chaos_returncode": rc,
        "checks": report["checks"],
        **summarize(report, args.nproc),
    }
    write_json(out / "e3.json", summ)
    for key in ("same_w", "resharded"):
        print(f"[e3] {key}: n={summ[key]['n']} {summ[key]['restart_ms_median']}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
