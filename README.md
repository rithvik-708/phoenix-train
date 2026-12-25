# phoenix-train

**Fault-tolerant FSDP2 training with near-zero-stall async checkpointing, load-time resharding, and an elastically deterministic data loader.**

[![ci](https://github.com/rithvik-708/phoenix-train/actions/workflows/ci.yml/badge.svg)](https://github.com/rithvik-708/phoenix-train/actions/workflows/ci.yml)

> **Status: work in progress (week 7 of 8: GPU experiments scripted, not yet run).** No performance claims yet. Every number in this README
> will be measured and linked to raw results in `results/`. The target claim is in [docs/SPEC.md](docs/SPEC.md) §0.

## What works today

- Llama-style decoder (RMSNorm, RoPE, SwiGLU, GQA) sharded with FSDP2 (`fully_shard` per block + root).
- Runs on **CPU + gloo**, so the whole correctness suite runs without a GPU (locally and in CI).
- Fixed global batch in sequences, so `grad_accum = global_batch / (W × micro_batch)` and the
  optimization is the same at any world size W. Tested at W = 1, 2, 3, 4: losses agree to 1e-5;
  parameters agree to fp32 noise on ≥ 99.99% of elements (why not 100%: [POSTMORTEM.md](POSTMORTEM.md)).
- **Deterministic streaming data loader** ([DESIGN.md §1](DESIGN.md#1-data-deterministic-streaming-loader)):
  pre-tokenized 128 MB shards with sha256s and an atomic manifest. The global order doesn't depend
  on world size (two-level shuffle: shards, then a keyed Feistel permutation inside blocks of
  shards), O(1) seek, and resumable state of two integers `{epoch, samples_consumed}`. Tested:
  resume at any point equals the uninterrupted stream, including across epoch boundaries and from
  W=2 to W=3. Every step logs `batch_hash = xxh64(sorted global sample ids)` as the proof hook.
- Local shard cache with a hard byte limit, verified atomic fills, and background prefetch.
- **Sharded checkpointer with a two-phase commit** ([DESIGN.md §2](DESIGN.md#2-checkpointer-synchronous-week-3)):
  one 4 KiB-aligned file per rank, then an atomic `manifest.json` as the single commit point;
  each chunk records its rectangle in the global tensor and an xxh64 checksum. Captures params,
  optimizer state (keyed by parameter name), scheduler, per-rank RNG, loader position and config
  hash. Load scans for the newest valid manifest and falls back past corrupt or incomplete ones.
  **Bitwise resume** is tested in fresh processes at W = 2 and 3: losses and every parameter and
  optimizer tensor are identical to an uninterrupted run.
- **Load-time resharding** ([DESIGN.md §3](DESIGN.md#3-load-time-resharding-week-4)): a checkpoint
  saved at any W loads at any W′, including uneven and empty FSDP2 shards, by intersecting each
  rank's target rows with the saved chunks. Tested for all 16 (W, W′) in {1,2,3,4}²: every
  reconstructed parameter and optimizer tensor is exactly equal to the original. Elastic resume
  (4 → 2, 2 → 3) reads identical batches (100% `batch_hash` match). Losses aren't bitwise equal,
  because reduction order depends on W: measured max |Δloss| 9.5e-7 over 6 resumed steps of the
  test config. Overlapping chunks are read whole to verify checksums, which costs up to W′× reads
  when loading a W=1 checkpoint ([§3.3](DESIGN.md#33-integrity-vs-ranged-reads-a-deliberate-deviation-from-spec-32)).
- **Async checkpointing** ([DESIGN.md §4](DESIGN.md#4-async-checkpointing-week-5)): training blocks
  only for a copy into a reused shared-memory staging buffer; a per-rank writer process (no torch
  import, dies with its trainer) persists the file, and rank 0's writer commits by renaming an
  in-flight directory into place. No collective per save. Measured on a laptop CPU (`tiny`,
  W=2): the stall drops from ~355 ms (sync) to ~15 ms, with time-to-durable about the same (~350 ms).
  **Crash consistency** is property-tested: 200 random writer kills (random bytes of the rank
  file and every step of the commit) never yield a partial checkpoint, always load the newest
  committed one, and the next save commits. The GPU path (side-stream copy into pinned memory)
  is written but not yet run.
- **Fault tolerance** ([DESIGN.md §5](DESIGN.md#5-fault-tolerance-and-chaos-week-6)): `phoenix-run`
  relaunches torchrun after any failure and drops to W−1 after repeated failures without
  progress. The trainer resumes from the newest valid checkpoint and reshards it if W changed.
  Hangs are caught by per-step heartbeats in the rendezvous store and a watchdog on every rank,
  so a frozen rank 0 is caught too. A failed save (full disk, dead writer) is logged and
  training goes on.
- **Chaos harness with goodput accounting**: Poisson-scheduled SIGKILLs, SIGSTOPs, writer kills
  mid-persist, flipped checkpoint bytes, disk-full windows and lost GPUs. Each recovery is checked
  against what must happen, and every computed step's `batch_hash` is checked against the
  uninterrupted order. The report gives goodput, lost work, restart time by phase (spawn,
  import, rendezvous, read, reshard, seek, warmup) and the Young/Daly prediction from the run's
  own δ, MTBF and R. On a laptop CPU (W=3, `tiny`) there were 30 minutes of Poisson faults
  (MTBF 150 s): 11 faults of all six kinds, every recovery as required, 1689/1689 batch hashes
  matching, and goodput **0.930** against **0.941** predicted
  ([results/cpu-laptop/chaos_30min.json](results/cpu-laptop/chaos_30min.json), DESIGN §5.7).
- Per-step JSONL metrics: step, loss, grad_norm, lr, tokens/s, step time, MFU, `ckpt_blocking_ms`,
  `ckpt_committed_step` / `ckpt_durable_ms` (async), `batch_hash`, wall time and attempt; plus a
  run event log (launches, exits, faults, commits, failed saves, hangs).

## Quickstart (CPU)

```bash
make setup         # uv sync (CPU torch wheel)
make check         # ruff, mypy, unit tests, distributed (gloo) tests
make data-tiny     # synthetic 4M-token corpus (seconds, offline)
make train-tiny    # 2 gloo ranks, 50 steps -> runs/tiny-w2/metrics.jsonl
make data          # FineWeb-Edu, GPT-2 BPE, 500M tokens (long download; GPU configs use it)
make bench-e6      # loader throughput, seek time, cache sweep
make resume-demo   # SIGKILL a 2-rank run mid-training, resume, compare all steps bitwise
make elastic-demo  # same, but kill at 3 ranks and resume on 2
make bench-ckpt    # checkpoint stall: sync vs async, plan cache, writer cost, dedup balance
make chaos-smoke   # every fault kind once under phoenix-run (W=2): a few minutes
make chaos         # 30 min of Poisson faults at W=3 -> results/cpu-laptop/chaos_30min.json
make spike         # prints FSDP2 shard shapes for W = 2, 3, 4
make bench-dry     # the week-7 GPU run list (E1-E5 + plots) rehearsed on CPU at tiny scale
```

## Roadmap

| Week | Deliverable |
|---|---|
| 1 ✅ | Trainer (`tiny`, FSDP2 on gloo), JSONL metrics, CI skeleton |
| 2 ✅ | Data prep + deterministic streaming loader with 2-integer resumable state |
| 3 ✅ | Sync checkpointer: manifest, two-phase commit, RNG/loader state, **bitwise resume test** |
| 4 ✅ | Load-time resharding of uneven FSDP shards (all W→W′ in {1,2,3,4}²) |
| 5 ✅ (CPU) | Async: staging buffer, writer process, plan cache, dedup, 200-kill crash test. The GPU side-stream path and nsys trace are still to run |
| 6 ✅ (CPU) | Supervisor, heartbeat watchdog, chaos harness, goodput accounting; 30-min CPU chaos run recovers from every fault type. NCCL hangs and a real-disk quota on the GPU node are still to run |
| 7 (scripted) | 4× A100 benchmarks against PyTorch DCP: E1–E5 scripts, DCP baseline checkpointer, sharded init, plots; rehearsed on CPU (`make bench-dry`), GPU session pending ([runbook](docs/RUNBOOK-gpu.md)) |
| 8 | Write-up |

## Out of scope

Pipeline parallelism, MoE/expert parallelism, multi-node over InfiniBand. This is not a training
framework: the trainer is deliberately minimal and the infrastructure is the product.

## Docs

- [docs/SPEC.md](docs/SPEC.md): full project spec
- [DESIGN.md](DESIGN.md): data loader and checkpoint formats, commit protocol, design choices
- [docs/notes/fsdp2-sharding.md](docs/notes/fsdp2-sharding.md): observed FSDP2 dim-0 sharding (uneven and empty shards)
- [docs/notes/ft-spike.md](docs/notes/ft-spike.md): what torchrun and gloo do when a rank hangs
- [docs/RUNBOOK-gpu.md](docs/RUNBOOK-gpu.md): the GPU session (E1–E5): what to rent, the run list, time and cost
- [POSTMORTEM.md](POSTMORTEM.md): what broke during development and why
