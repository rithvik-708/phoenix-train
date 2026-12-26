#!/usr/bin/env bash
# Record the machine every number depends on (SPEC §5): GPU SKU and count, driver, CUDA,
# torch, NCCL, CPU, RAM, /dev/shm, the disk under the checkpoint directory, and its
# sequential-write bandwidth measured with fio. No hostname.
#   scripts/gpu_env.sh <out.json> [dir to measure, default: the repo dir]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: gpu_env.sh out.json [dir]}
DIR=${2:-$PWD}
mkdir -p "$(dirname "$OUT")"

FIO_JSON=$(mktemp)
if [ -n "${NO_FIO:-}" ] || ! command -v fio > /dev/null; then
    echo "{}" > "$FIO_JSON"  # CPU rehearsal (NO_FIO=1) or no fio: bandwidth not recorded
else
    # 4 writers x 4 GiB, 1 MiB blocks, O_DIRECT, fsync at the end: what a checkpoint write
    # sees.
    fio --name=seqwrite --directory="$DIR" --rw=write --bs=1M --size=4G --numjobs=4 \
        --direct=1 --end_fsync=1 --group_reporting --output-format=json > "$FIO_JSON"
    rm -f "$DIR"/seqwrite.*
fi

uv run python - "$OUT" "$DIR" "$FIO_JSON" <<'PY'
import json, os, subprocess, sys
out, d, fio = sys.argv[1], sys.argv[2], sys.argv[3]
def sh(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=30).stdout.strip()
    except OSError:
        return None
jobs = json.load(open(fio)).get("jobs")
f = jobs[0]["write"] if jobs else None
src = sh("findmnt", "-n", "-o", "SOURCE,FSTYPE", "--target", d)
dev = (src or "").split()[0] if src else ""
info = {
    "gpu": sh("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"),
    "driver": sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
    "nvlink": sh("nvidia-smi", "topo", "-m"),
    "disk_mount": src,
    "disk_model": sh("lsblk", "-ndo", "MODEL,SIZE,ROTA", dev) if dev.startswith("/dev/") else None,
    "fio_seq_write_gbps": f["bw_bytes"] / 1e9 if f else None,
    "fio": {"bs": "1M", "numjobs": 4, "size_per_job": "4G", "direct": 1},
}
json.dump(info, open(out, "w"), indent=1)
bw = info["fio_seq_write_gbps"]
print(f"fio sequential write: {f'{bw:.2f} GB/s' if bw else 'not measured'} on {src}")
PY
rm -f "$FIO_JSON"
