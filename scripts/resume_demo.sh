#!/usr/bin/env bash
# Kill a 2-process CPU run with SIGKILL mid-training, resume it, and compare every step with an
# uninterrupted run. Usage: scripts/resume_demo.sh [steps=30] [kill_at=25] [every=10]
set -euo pipefail
STEPS=${1:-30}; KILL_AT=${2:-25}; EVERY=${3:-10}
R=runs/resume-demo
rm -rf "$R"; mkdir -p "$R"
TR=(uv run torchrun --standalone --nproc-per-node=2 -m phoenix.train.trainer
    --config configs/tiny.yaml --steps "$STEPS")

echo "== uninterrupted run"
"${TR[@]}" --out "$R/straight" --resume none > "$R/straight.log" 2>&1

echo "== run with ckpt every $EVERY, SIGKILL after step $KILL_AT"
"${TR[@]}" --out "$R/killed" --ckpt-every "$EVERY" > "$R/killed.log" 2>&1 &
until [ "$(cat "$R/killed/metrics.jsonl" 2>/dev/null | wc -l)" -ge "$KILL_AT" ]; do sleep 0.2; done
pkill -9 -f -- "--out $R/killed" || true
wait || true
sleep 1
if pgrep -f -- "--out $R/killed" > /dev/null; then echo "kill failed"; exit 1; fi
echo "killed after $(wc -l < "$R/killed/metrics.jsonl") steps; committed: $(ls "$R/killed/ckpt" | tr '\n' ' ')"

echo "== resume (auto: newest valid checkpoint)"
"${TR[@]}" --out "$R/killed" --ckpt-every "$EVERY" 2>&1 | grep -E "resumed" || true

uv run python - "$R" "$STEPS" <<'PY'
import json, sys
r, n = sys.argv[1], int(sys.argv[2])
def last(p):  # a resumed run re-logs the steps after the checkpoint; the last record wins
    d = {}
    for line in open(p):
        try:
            rec = json.loads(line)
        except ValueError:  # a SIGKILL can tear the last line
            continue
        d[rec["step"]] = rec
    return d
a, b = last(f"{r}/straight/metrics.jsonl"), last(f"{r}/killed/metrics.jsonl")
same = sum(a[s]["loss"] == b[s]["loss"] and a[s]["batch_hash"] == b[s]["batch_hash"]
           for s in range(1, n + 1))
ms = [round(b[s]["ckpt_blocking_ms"]) for s in sorted(b) if b[s]["ckpt_blocking_ms"] is not None]
print(f"bitwise-equal steps (loss + batch_hash): {same} of {n}; sync save blocking ms: {ms}")
sys.exit(0 if same == n else 1)
PY
