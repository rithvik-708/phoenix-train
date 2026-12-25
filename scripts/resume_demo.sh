#!/usr/bin/env bash
# SIGKILL a CPU run mid-training, resume it (optionally at another world size), and compare
# every step with an uninterrupted run.
#   scripts/resume_demo.sh [steps=30] [kill_at=25] [every=10] [nproc=2] [nproc_resume=nproc]
# Same world size: losses must be bitwise equal. Different: batch_hash must match on every
# step (same data), and the max |Δloss| is reported (reduction order changes with W).
set -euo pipefail
STEPS=${1:-30}; KILL_AT=${2:-25}; EVERY=${3:-10}; NPROC=${4:-2}; NPROC_RESUME=${5:-$NPROC}
R=runs/resume-demo-w${NPROC}-w${NPROC_RESUME}
rm -rf "$R"; mkdir -p "$R"
train() {  # nproc, then trainer args
    local n=$1; shift
    uv run torchrun --standalone --nproc-per-node="$n" -m phoenix.train.trainer \
        --config configs/tiny.yaml --steps "$STEPS" "$@"
}

echo "== uninterrupted run, W=$NPROC"
train "$NPROC" --out "$R/straight" --resume none > "$R/straight.log" 2>&1

echo "== W=$NPROC with ckpt every $EVERY, SIGKILL after step $KILL_AT"
train "$NPROC" --out "$R/killed" --ckpt-every "$EVERY" > "$R/killed.log" 2>&1 &
until [ "$(cat "$R/killed/metrics.jsonl" 2>/dev/null | wc -l)" -ge "$KILL_AT" ]; do sleep 0.2; done
pkill -9 -f -- "--out $R/killed" || true
wait || true
sleep 1
if pgrep -f -- "--out $R/killed" > /dev/null; then echo "kill failed"; exit 1; fi
# Async checkpoint writers die with their trainer (PR_SET_PDEATHSIG); none may be left.
if pgrep -f "phoenix.ckpt.writer" > /dev/null; then echo "orphan checkpoint writer"; exit 1; fi
echo "killed after $(wc -l < "$R/killed/metrics.jsonl") steps; committed: $(ls "$R/killed/ckpt" | tr '\n' ' ')"

echo "== resume at W=$NPROC_RESUME (auto: newest valid checkpoint)"
train "$NPROC_RESUME" --out "$R/killed" --ckpt-every "$EVERY" 2>&1 | grep -E "resum" || true

uv run python - "$R" "$STEPS" "$NPROC" "$NPROC_RESUME" <<'PY'
import json, sys
r, n, w0, w1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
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
steps = range(1, n + 1)
hashes = sum(a[s]["batch_hash"] == b[s]["batch_hash"] for s in steps)
bitwise = sum(a[s]["loss"] == b[s]["loss"] for s in steps)
dmax = max(abs(a[s]["loss"] - b[s]["loss"]) for s in steps)
ms = [round(b[s]["ckpt_blocking_ms"], 1) for s in sorted(b) if b[s]["ckpt_blocking_ms"] is not None]
dur = [round(b[s]["ckpt_durable_ms"]) for s in sorted(b) if b[s].get("ckpt_durable_ms") is not None]
print(f"W {w0}->{w1}: batch_hash match {hashes}/{n}; bitwise-equal losses {bitwise}/{n}; "
      f"max |dloss| {dmax:.2e}; save blocking ms {ms}; time-to-durable ms {dur}")
ok = hashes == n and (bitwise == n if w0 == w1 else True)
sys.exit(0 if ok else 1)
PY
