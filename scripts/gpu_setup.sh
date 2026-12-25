#!/usr/bin/env bash
# One-time setup on a rented GPU box (Ubuntu, root SSH). Run from the repo root, which should
# sit on the local NVMe disk (checkpoints and runs go under it):
#   scripts/gpu_setup.sh
# Installs uv and the locked dependencies, swaps the CPU torch wheel for a CUDA one, installs
# fio and tmux, and generates the benchmark dataset (synthetic, GPT-2 vocab: ~1 min, no
# download). Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
missing=()
for t in fio tmux rsync; do command -v "$t" > /dev/null || missing+=("$t"); done
if [ ${#missing[@]} -gt 0 ]; then
    if [ "$(id -u)" -eq 0 ]; then apt-get update -qq && apt-get install -y -qq "${missing[@]}"
    else echo "install these first (no root): ${missing[*]}"; exit 1; fi
fi

uv sync --frozen --group bench

# The lockfile pins torch 2.16.0 from the CPU index (laptop + CI). Here: the same version's
# CUDA build, which exists only for CUDA 13.2. CUDA 13 needs an R580-series or newer driver
# (NVIDIA's CUDA 13 release notes); on an older one, stop rather than silently run a torch
# version none of this code was tested with. PHOENIX_TORCH overrides (e.g. 2.14.1+cu126,
# untested: dcp_ckpt touches DCP internals that change between versions).
TORCH=${PHOENIX_TORCH:-2.16.0+cu132}
IDX=${TORCH##*+}
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ -z "${PHOENIX_TORCH:-}" ] && [ "${driver%%.*}" -lt 580 ]; then
    echo "driver $driver is older than R580: torch $TORCH (CUDA 13.2) will not run on it."
    echo "Pick an image with a newer driver, or set PHOENIX_TORCH=2.14.1+cu126 (untested)."
    exit 1
fi
echo "driver $driver -> torch $TORCH"
# Only the PyTorch index: with PyPI as an extra index uv takes torch from PyPI instead.
uv pip install --reinstall-package torch "torch==$TORCH" \
    --index-url "https://download.pytorch.org/whl/$IDX"

# Every later `uv run` must not re-sync, or it would put the CPU wheel back.
echo "export UV_NO_SYNC=1" > .gpu-env
export UV_NO_SYNC=1
uv run python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA torch installed but no GPU visible"
print(f"torch {torch.__version__} CUDA {torch.version.cuda} NCCL "
      f"{'.'.join(map(str, torch.cuda.nccl.version()))}; {torch.cuda.device_count()}x "
      f"{torch.cuda.get_device_name(0)}")
PY

if [ ! -f data/synth-gpt2/manifest.json ]; then
    uv run python -m phoenix.data.prep synthetic --out data/synth-gpt2 --tokens 1B --vocab 50257
fi
echo "setup done. Next: source .gpu-env && scripts/gpu_smoke.sh"
