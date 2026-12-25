#!/usr/bin/env bash
# The paid 4x A100 run list (SPEC §5-6), scripted so no thinking happens on the meter.
#   source .gpu-env && tmux new -s bench scripts/bench_all.sh
# Order follows the cut line: E1 and E4 can never be dropped, so they run first. Every step
# writes into $OUT and is skipped if its result already exists, so after an interruption
# (SSH drop, a crash) just run this again. ONLY=e1,e4 runs a subset. Everything is logged to
# $OUT/bench_all.log. Copy results back from the laptop with rsync (docs/RUNBOOK-gpu.md).
#
# Every size and duration is a variable, so the laptop rehearses this same script at tiny
# scale on CPU (scripts/bench_dry.sh); the defaults are the GPU run.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export UV_NO_SYNC=1
NPROC=${NPROC:-4}
OUT=${OUT:-results/gpu/${RUN_ID:-main}}  # fixed default: a rerun after midnight resumes
DATA=${DATA:-data/synth-gpt2}
ONLY=${ONLY:-e1,e4,e5,e3,e2,nsys}
E1_MODELS=${E1_MODELS:-125m 1b 3b}
E1_SAVES=${E1_SAVES:-4}
E4_MODEL=${E4_MODEL:-1b}
E4_EVERY=${E4_EVERY:-5,12,30,75}
E4_MTBF=${E4_MTBF:-180}
E4_WINDOW=${E4_WINDOW:-900}
E4_START=${E4_START:-60}
E5_MODEL=${E5_MODEL:-125m}
E5_ARGS=${E5_ARGS:---steps 300 --kill-at 170 --ckpt-every 50}
E3_MODELS=${E3_MODELS:-125m 1b 3b}
E3_CRASHES=${E3_CRASHES:-3}
E3_START=${E3_START:-60}
E2_MODEL=${E2_MODEL:-1b}
HANG_TIMEOUT=${HANG_TIMEOUT:-300}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/bench_all.log") 2>&1
want() { [[ ",$ONLY," == *",$1,"* ]]; }
PY="uv run python"
TR="uv run torchrun --standalone --nproc-per-node=$NPROC"
t0=$(date +%s)
log() { echo "[bench_all +$(( ($(date +%s) - t0) / 60 ))m] $*"; }
cfg() {  # cfg <model>: configs/<model>.yaml on the benchmark dataset
    [ -f "$OUT/cfg/$1.yaml" ] || $PY -c "import sys; sys.path.insert(0, 'bench'); \
from common import derive_config as d; d('configs/$1.yaml', '$OUT/cfg/$1.yaml', \
data={'path': '$DATA'})"
    echo "$OUT/cfg/$1.yaml"
}
failed=()

[ -f "$OUT/env.json" ] || scripts/gpu_env.sh "$OUT/env.json" "$PWD"
export PHOENIX_BENCH_ENV=$PWD/$OUT/env.json

# E1: every method, every size. ~5 / 12 / 25 min.
if want e1; then
    for m in $E1_MODELS; do
        [ -f "$OUT/e1_$m.json" ] && { log "E1 $m: done"; continue; }
        log "E1 $m"
        $TR bench/e1_stall.py --config "$(cfg "$m")" --suite e1 --saves "$E1_SAVES" \
            --root "$OUT/ckpt-tmp" --out "$OUT/e1_$m.json" || failed+=("e1_$m")
    done
fi

# E4: goodput vs T, phoenix vs DCP sync, same fault times for every run. 8 x 15 min.
if want e4; then
    log "E4 $E4_MODEL"
    $PY bench/e4_goodput.py --config "$(cfg "$E4_MODEL")" --data "$DATA" --nproc "$NPROC" \
        --methods async,dcp --every "$E4_EVERY" --mtbf-s "$E4_MTBF" \
        --window-s "$E4_WINDOW" --start-s "$E4_START" --hang-timeout-s "$HANG_TIMEOUT" \
        --seed 0 --out "$OUT/e4_$E4_MODEL" || failed+=("e4_$E4_MODEL")
fi

# E5: elastic determinism, W -> W/2. ~8 min at 125m.
if want e5; then
    log "E5 $E5_MODEL"
    # shellcheck disable=SC2086  # E5_ARGS is a list of flags
    $PY bench/e5_elastic.py --config "$(cfg "$E5_MODEL")" --data "$DATA" --nproc "$NPROC" \
        --nproc-resume $(( NPROC > 1 ? NPROC / 2 : 1 )) $E5_ARGS \
        --out "$OUT/e5_$E5_MODEL" || failed+=("e5_$E5_MODEL")
fi

# E3: restart breakdown, same-W and resharded (W -> W-1). ~7 / 13 / 17 min.
# Gap and checkpoint interval per size: a new checkpoint must land between crashes.
if want e3; then
    for m in $E3_MODELS; do
        case $m in
            3b) gap=120; every=3 ;;
            1b) gap=90; every=5 ;;
            125m) gap=45; every=10 ;;
            *) gap=20; every=5 ;;  # tiny (CPU rehearsal)
        esac
        log "E3 $m"
        $PY bench/e3_restart.py --config "$(cfg "$m")" --data "$DATA" --nproc "$NPROC" \
            --crashes "$E3_CRASHES" --gap-s "$gap" --start-s "$E3_START" \
            --ckpt-every "$every" --hang-timeout-s "$HANG_TIMEOUT" --out "$OUT/e3_$m" \
            || failed+=("e3_$m")
    done
fi

# E2: the ablation ladder. ~12 min at 1b.
if want e2; then
    if [ -f "$OUT/e2_$E2_MODEL.json" ]; then log "E2 $E2_MODEL: done"; else
        log "E2 $E2_MODEL"
        $TR bench/e1_stall.py --config "$(cfg "$E2_MODEL")" --suite e2 --saves "$E1_SAVES" \
            --root "$OUT/ckpt-tmp" --out "$OUT/e2_$E2_MODEL.json" || failed+=("e2_$E2_MODEL")
    fi
fi

# nsys: training kernels running on while the writer does IO (E1's screenshot). ~5 min.
if want nsys && command -v nsys > /dev/null && [ ! -f "$OUT/nsys_$E2_MODEL.nsys-rep" ]; then
    log "nsys $E2_MODEL"
    # shellcheck disable=SC2086  # TR is a command line
    nsys profile -o "$OUT/nsys_$E2_MODEL" -f true --trace=cuda,nvtx,osrt \
        $TR bench/e1_stall.py --config "$(cfg "$E2_MODEL")" --methods phoenix --saves 2 \
        --baseline-steps 2 --root "$OUT/ckpt-tmp" --out "$OUT/nsys_e1_$E2_MODEL.json" \
        || failed+=("nsys_$E2_MODEL")
fi

rm -rf "$OUT/ckpt-tmp"
uv run --group bench python bench/plot.py "$OUT" || failed+=(plots)
log "finished; failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
