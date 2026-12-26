#!/usr/bin/env bash
# Rehearse the GPU session on the laptop CPU: the same gpu_smoke.sh and bench_all.sh that
# run on the meter, at tiny scale (W=2, gloo, CUDA hidden). Proves the scripts, the JSON and
# the plots; the numbers are meaningless. About 20 minutes.
#   scripts/bench_dry.sh [out, default runs/bench-dry]
set -euo pipefail
cd "$(dirname "$0")/.."
# Laptop guard (POSTMORTEM: two OOMs): run inside a memory-capped cgroup, so if the rehearsal
# outgrows it, only the rehearsal is killed. CAP=... to change, PHOENIX_GUARDED=1 to skip.
if [ -z "${PHOENIX_GUARDED:-}" ] && command -v systemd-run > /dev/null; then
    exec systemd-run --user --scope -q -p MemoryMax="${CAP:-4G}" -p MemorySwapMax=0 \
        env PHOENIX_GUARDED=1 "$0" "$@"
fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 NO_FIO=1 NO_NSYS=1
OUT=${1:-runs/bench-dry}
rm -rf "$OUT"
SMOKE_MODEL=tiny SMOKE_DATA=data/synthetic-tiny SMOKE_OUT="$OUT/smoke" \
    scripts/gpu_smoke.sh 2
NPROC=2 OUT="$OUT" DATA=data/synthetic-tiny ONLY=e1,e4,e5,e3,e2 \
    E1_MODELS=tiny E1_SAVES=3 E4_MODEL=tiny E4_EVERY=5,20 E4_MTBF=20 E4_WINDOW=60 \
    E4_START=10 E5_MODEL=tiny E5_ARGS="--steps 40 --kill-at 25 --ckpt-every 10" \
    E3_MODELS=tiny E3_CRASHES=1 E3_START=15 E2_MODEL=tiny HANG_TIMEOUT=10 \
    scripts/bench_all.sh
