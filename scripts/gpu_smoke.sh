#!/usr/bin/env bash
# First thing on any GPU box, before the paid run list (SPEC §6: "a 5-minute smoke run
# first"). About 10 minutes. Every step here exercises a code path that has only ever run on
# CPU + gloo: NCCL, pinned staging + side-stream copies, the DCP baselines on GPU, the hang
# watchdog while ranks sit in NCCL collectives, and nsys. Stop at the first failure.
#   source .gpu-env && scripts/gpu_smoke.sh [nproc, default: all GPUs up to 4]
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_NO_SYNC=1
if [ -n "${1:-}" ]; then NPROC=$1; else
    NGPU=$(nvidia-smi -L | wc -l); NPROC=$(( NGPU < 4 ? NGPU : 4 )); fi
# The CPU rehearsal sets SMOKE_MODEL=tiny SMOKE_DATA=data/synthetic-tiny NO_FIO=1 and hides
# the GPU; the defaults are the GPU run.
MODEL=${SMOKE_MODEL:-125m}
SDATA=${SMOKE_DATA:-data/synth-gpt2}
OUT=${SMOKE_OUT:-runs/smoke}; rm -rf "$OUT"; mkdir -p "$OUT"
PY="uv run python"
step() { echo; echo "== [smoke] $*"; }
cfg() {  # cfg <base> <out> : base config on the benchmark dataset
    $PY -c "import sys; sys.path.insert(0, 'bench'); from common import derive_config as d; \
d('$1', '$2', data={'path': '$SDATA'})"
}

step "1/6 environment + fio on $(pwd)"
scripts/gpu_env.sh "$OUT/env.json" "$PWD"
export PHOENIX_BENCH_ENV=$PWD/$OUT/env.json

step "2/6 host memory for checkpoint staging"
$PY - <<'PY'
import os
mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
st = os.statvfs("/dev/shm")
shm, ram = st.f_blocks * st.f_frsize / 2**30, mi["MemTotal"] / 2**20
# 3b: ~37.5 GB of params + AdamW state per node (fp32) staged once; DCP's process-based
# async stages its own copy; torch.save gathers the full state on rank 0.
print(f"RAM {ram:.0f} GiB, /dev/shm {shm:.0f} GiB")
if shm < 45:
    print("WARNING: /dev/shm < 45 GiB: 3b staging will fail. Fix: mount -o remount,size=80G "
          "/dev/shm, or export PHOENIX_STAGING_DIR=<a tmpfs with room>")
if ram < 200:
    print("WARNING: < 200 GiB RAM: drop 3b from E1 (torch_save gathers ~37 GB on rank 0, "
          "DCP-process stages another copy)")
PY

cfg "configs/$MODEL.yaml" "$OUT/m.yaml"
step "3/6 trainer on NCCL: $MODEL, W=$NPROC, async ckpt every 5 (pinned + side stream)"
timeout 600 uv run torchrun --standalone --nproc-per-node="$NPROC" -m phoenix.train.trainer \
    --config "$OUT/m.yaml" --steps 15 --ckpt-every 5 --out "$OUT/train" 2>&1 | tail -4
W2=$(( NPROC > 1 ? NPROC / 2 : 1 ))
echo "-- resume at W=$W2 (resharded on GPU) to step 20"
timeout 600 uv run torchrun --standalone --nproc-per-node="$W2" -m phoenix.train.trainer \
    --config "$OUT/m.yaml" --steps 20 --ckpt-every 5 --out "$OUT/train" 2>&1 \
    | grep -E "resumed|step +20" || { echo "resume failed"; exit 1; }

step "4/6 E1 methods on GPU ($MODEL, 2 saves each)"
timeout 900 uv run torchrun --standalone --nproc-per-node="$NPROC" bench/e1_stall.py \
    --config "$OUT/m.yaml" --saves 2 --baseline-steps 2 --root "$OUT/e1-ckpt" \
    --out "$OUT/e1_smoke.json" 2>&1 | grep -E "^\[e1\]"
$PY - "$OUT/e1_smoke.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
m = r["methods"]["phoenix"]
print(f"pinned staging + side stream: phoenix δ {m['blocking_ms_steady']['median']:.0f} ms "
      f"vs dcp {r['methods']['dcp']['blocking_ms_steady']['median']:.0f} ms")
PY

if [ "$NPROC" -ge 2 ]; then
    step "5/6 watchdog with ranks in NCCL collectives: crash, then a SIGSTOPped rank"
    timeout 900 $PY -m phoenix.chaos.run --config "$OUT/m.yaml" --nproc "$NPROC" \
        --min-nproc "$NPROC" --steps 100000 --ckpt-every 10 --hang-timeout-s 30 \
        --faults crash,hang --fixed-gap-s 75 --start-s 45 --stop-after-s 200 \
        --oom-score-adj 0 --out "$OUT/chaos" 2>&1 | grep -E "^\[chaos\]"
    grep -q '"every_fault_kind_recovered": true' "$OUT/chaos/chaos_report.json" \
        || { echo "chaos smoke failed: see $OUT/chaos"; exit 1; }
else
    step "5/6 skipped: the hang watchdog needs W >= 2"
fi

step "6/6 nsys"
if [ -z "${NO_NSYS:-}" ] && command -v nsys > /dev/null; then
    timeout 600 nsys profile -o "$OUT/nsys_smoke" -f true --trace=cuda,nvtx,osrt \
        uv run torchrun --standalone --nproc-per-node="$NPROC" bench/e1_stall.py \
        --config "$OUT/m.yaml" --methods phoenix --saves 2 --baseline-steps 2 \
        --root "$OUT/e1-ckpt" --out "$OUT/e1_nsys.json" > "$OUT/nsys.log" 2>&1
    ls -la "$OUT"/nsys_smoke.*
else
    echo "nsys not found: apt-get install nsight-systems-cli (NVIDIA CUDA apt repo), or skip"
    echo "the timeline screenshot. Everything else in the run list works without it."
fi
echo; echo "== [smoke] PASS. Results in $OUT. Next: tmux new -s bench scripts/bench_all.sh"
