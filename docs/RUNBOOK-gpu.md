# GPU runbook (week 7): E1–E5 on rented GPUs

Everything that runs on the meter is scripted. `make bench-dry` runs the same
`gpu_smoke.sh` and `bench_all.sh` on the laptop CPU at `tiny` scale (W=2, gloo, GPU hidden),
inside a memory-capped cgroup. What it cannot rehearse: `gpu_setup.sh` (the CUDA wheel
install was only resolved with `uv pip install --dry-run`), `fio`, nsys, and every CUDA/NCCL
code path. This page is the order of operations.

## 0. Before renting

- `make bench-dry` passes on the laptop (about 20 min; numbers are meaningless).
- The commit to run is pushed, or you rsync the working tree (step 2). The VM never gets
  your git credentials: the repo is public, and results come back by rsync.

## 1. What to rent

| Phase | Machine | Time | Purpose |
|---|---|---|---|
| A. Bring-up (recommended first) | 1× A100 / H100 / 4090, root SSH | ~1–2 h | `gpu_smoke.sh` steps 1–4 and 6 on one GPU: the pinned-staging + side-stream path and DCP on CUDA have never run. Fix bugs here at ~$1–2/h, not at 4× the price. |
| B. Main session | 4× A100 80GB **SXM** (NVLink), root SSH | ~5 h | `gpu_smoke.sh` (W=4, adds the NCCL hang test), then `bench_all.sh`. |

Requirements for B (the smoke test checks the first two):
- **Host RAM ≥ 256 GB, `/dev/shm` ≥ 45 GB.** 3b staging is ~37.5 GB per node (fp32 params +
  AdamW state). DCP's process-based async stages its own copy, and `torch.save` gathers the
  whole state on rank 0. Containers often cap `/dev/shm` at 64 MB: use a VM, or
  `mount -o remount,size=80G /dev/shm`, or set `PHOENIX_STAGING_DIR` to a big tmpfs.
- **Local NVMe ≥ 300 GB** for the repo, the dataset (2 GB) and checkpoints. E1 at 3b holds
  ~75 GB at once, and E4 deletes each run's checkpoints after its report.
- **An R580-series or newer NVIDIA driver.** torch 2.16.0's CUDA build exists only for
  CUDA 13.2, and CUDA 13 needs R580+ (check NVIDIA's CUDA 13 release notes for the exact
  minimum). On an older driver `gpu_setup.sh` stops. `PHOENIX_TORCH=2.14.1+cu126` overrides
  this, but that torch is untested here, so prefer picking an image with a new driver.
- nsys (`nsight-systems-cli`) for the E1 timeline. Optional: everything else runs without it.

## 2. On the box

```bash
# from the laptop: copy the tree (no .venv, data, runs or results)
rsync -az --exclude .venv --exclude data --exclude runs --exclude results \
    ./ root@<box>:/<nvme>/phoenix-train/
ssh root@<box>
cd /<nvme>/phoenix-train
scripts/gpu_setup.sh            # uv, deps, CUDA torch, fio, tmux, dataset (~5 min)
source .gpu-env                 # UV_NO_SYNC=1: keeps uv from putting the CPU wheel back
scripts/gpu_smoke.sh            # ~10 min; stops at the first failure
tmux new -s bench scripts/bench_all.sh    # detach: Ctrl-b d. Reattach: tmux attach -t bench
```

`bench_all.sh` is resumable. Each experiment skips work whose result file exists, so after
an SSH drop or a crash, rerun the same command. `ONLY=e1,e4 scripts/bench_all.sh` runs a
subset. `RUN_ID=x` picks the output directory `results/gpu/x` (default `main`).

## 3. The run list (`scripts/bench_all.sh`), in cut-line order

| # | Experiment | What | Est. time (4× A100) |
|---|---|---|---|
| 0 | env | GPU, driver, CUDA, torch, NCCL, RAM, /dev/shm, disk, `fio` sequential write | 2 min |
| 1 | E1 | 6 methods (torch.save, DCP sync, DCP async thread / process, phoenix with and without plan cache) × 125m / 1b / 3b, 4 saves each | 5 + 12 + 25 min |
| 2 | E4 | 1b, phoenix vs. DCP sync, T = 5/12/30/75 steps, crash faults with MTBF 180 s, same fault times in every 15-min window | 8 × 15 = 120 min |
| 3 | E5 | 125m, W=4 SIGKILLed after step 170, resumed on W=2, to step 300 | 8 min |
| 4 | E3 | 125m / 1b / 3b: 3 crashes at W=4, lose a GPU (→ W=3, resharded), 3 crashes at W=3 | 7 + 13 + 17 min |
| 5 | E2 | ablation ladder at 1b, one switch per rung | 12 min |
| 6 | nsys | 1b, phoenix saves under nsys | 5 min |
| 7 | plots | `results.md` + PNGs | 1 min |

Total ≈ 4 h of run time, plus setup and smoke. Budget **5–6 h** for session B.

**Cost (check current prices before renting):** 4× A100 80GB SXM is ~$1.2–2.0 per GPU-hour
on marketplace clouds, so ~$5–8/h, or **~$30–50 for session B**. Session A is ~$2–5. That is
inside SPEC §6's ~$35–50 plus ~$7–25.

If time runs short, cut from the bottom: E2, nsys, E3 at 3b. Never cut E1 or E4 (SPEC §8).
For a cheaper E4: `E4_EVERY=5,30,75 E4_WINDOW=600` (6 × 10 min).

## 4. Bring results home

```bash
# on the laptop
rsync -az root@<box>:/<nvme>/phoenix-train/results/gpu/ results/gpu/
rsync -az root@<box>:/<nvme>/phoenix-train/runs/smoke/ runs/gpu-smoke/   # optional
```

Then destroy the VM. Rename `results/gpu/<run>` to a pinned-env name
(e.g. `results/a100-80gb-sxm-x4/<date>/`) before committing. Commit only the JSON, the
`.mem.txt` files, `results.md` and the plots. `.nsys-rep` files are large: link them,
don't commit them.

## 5. What each script checks before trusting a number

- `gpu_smoke.sh`: NCCL training with async checkpoints (pinned + side stream), a resharded
  resume on GPU, every E1 method once, and a crash plus a SIGSTOPped rank under the chaos
  harness. The hang has never been tested on NCCL.
- Every E3/E4 chaos run also checks batch hashes against the data order, verifies every
  checkpoint left, and looks for surviving processes. A FAIL there means the number is
  suspect.
- E5 fails unless every step's batch hash matches the uninterrupted run.
