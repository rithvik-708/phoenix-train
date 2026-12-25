"""E4: goodput under chaos vs. checkpoint interval T, phoenix vs. DCP (SPEC §5).

  python bench/e4_goodput.py --config configs/1b.yaml --data data/synth-gpt2 --nproc 4 \
      --methods async,dcp --every 5,10,20,40,80 --mtbf-s 300 --window-s 1200 --seed 0 \
      --out results/<env>/<run>/e4_1b

For every (method, T) pair: one chaos run of exactly --window-s seconds with SIGKILLs of a
random rank at Poisson times (MTBF --mtbf-s). Every run uses the same seed, so the same fault
times: the comparison across T and methods is paired, not just averaged. T is given in steps
(--every) and converted to seconds with the run's measured step time. Each run's goodput is
useful step time / window, and the harness also fits the Young/Daly prediction from that
run's own δ, MTBF and R. Idempotent: a (method, T) with a report is not rerun, so an
interrupted sweep resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import derive_config, env_info, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--methods", default="async,dcp", help="ckpt.mode values")
    ap.add_argument("--every", default="5,10,20,40,80", help="checkpoint intervals, in steps")
    ap.add_argument("--mtbf-s", type=float, default=300.0)
    ap.add_argument("--window-s", type=float, default=1200.0)
    ap.add_argument("--start-s", type=float, default=60.0, help="no faults before this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hang-timeout-s", type=float, default=300.0)
    ap.add_argument("--steps", type=int, default=100000, help="never reached: the run is timed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    runs: dict = {}
    rejected: dict = {}
    env = env_info()
    for method in args.methods.split(","):
        for every in [int(x) for x in args.every.split(",")]:
            name = f"{method}-every{every}"
            d = out / name
            if not (d / "report.json").exists():
                cfg = derive_config(
                    args.config,
                    d / "config.yaml",
                    data={"path": args.data},
                    ckpt={"mode": method, "keep": 2},
                )
                cmd = [
                    sys.executable, "-m", "phoenix.chaos.run",
                    "--config", cfg,
                    "--nproc", str(args.nproc),
                    "--min-nproc", str(args.nproc),  # crash faults only: W stays fixed
                    "--steps", str(args.steps),
                    "--ckpt-every", str(every),
                    "--hang-timeout-s", str(args.hang_timeout_s),
                    "--faults", "crash",
                    "--mtbf-s", str(args.mtbf_s),
                    "--duration-s", str(args.window_s),
                    "--stop-after-s", str(args.window_s),
                    "--start-s", str(args.start_s),
                    "--seed", str(args.seed),
                    "--out", str(d / "run"),
                    "--report", str(d / "report.json"),
                    "--oom-score-adj", "0",
                    "--permanent-after", "1000",  # W stays fixed
                ]  # fmt: skip
                print(f"[e4] {name}: " + " ".join(cmd), flush=True)
                subprocess.call(cmd)
                # GBs per run, and the sweep has many runs: keep metrics, events and report
                shutil.rmtree(d / "run" / "ckpt", ignore_errors=True)
            if not (d / "report.json").exists():
                print(f"[e4] {name}: no report (the run failed); see {d}/run", flush=True)
                continue
            rep = json.loads((d / "report.json").read_text())
            if not all(rep["checks"].values()):
                # A failed check (ended early, wrong data, corrupt checkpoint, survivors)
                # makes the goodput number untrustworthy: record why, not the number.
                bad = [k for k, v in rep["checks"].items() if not v]
                print(f"[e4] {name}: checks failed {bad}; point not recorded", flush=True)
                rejected[name] = bad
                write_json(out / "e4.json", {"env": env, "args": vars(args), "runs": runs,
                                             "rejected": rejected})  # fmt: skip
                continue
            g = rep["goodput"]
            runs[name] = {
                "method": method,
                "every_steps": every,
                "interval_s": (g.get("model") or {}).get("interval_s"),
                "goodput": g["goodput"],
                "wall_s": g["wall_s"],
                "restarts": g["restarts"],
                "median_step_s": g["median_step_s"],
                "ckpt_stall_s": g["ckpt_stall_s"],
                "lost_s": g["lost_s"],
                "downtime_s": g["downtime_s"],
                "model": g.get("model"),
                "checks": rep["checks"],
            }
            print(
                f"[e4] {name}: goodput {g['goodput']:.3f}, restarts {g['restarts']}, "
                f"stall {g['ckpt_stall_s']:.1f}s, lost {g['lost_s']:.1f}s",
                flush=True,
            )
            write_json(
                out / "e4.json",
                {"env": env, "args": vars(args), "runs": runs, "rejected": rejected},
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
