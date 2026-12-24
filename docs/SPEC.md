# phoenix-train: Project Spec

**Fault-tolerant FSDP2 training with near-zero-stall async checkpointing, load-time resharding, and an elastically deterministic data loader.**

Status: draft spec, 2026-12-24. Start after the interview sprint (03/01); CPU scaffolding can start earlier.
Working name `phoenix-train` (rename freely).

---

## 0. The one-sentence pitch (what the README opens with)

> Cut the FSDP2 checkpoint stall for a [1B/3B] Llama-style model on 4× A100 from **[X] s** (DCP sync save) to **[Y] s**. A save made on 4 GPUs resumes on 2 GPUs with no offline conversion, and every step reads the same data as the uninterrupted run (verified by hashing each step's batch). It recovers on its own from random SIGKILLs at **[Z]% goodput**, against a Young/Daly optimum of **[Z*]%**.

Every bracket gets filled with a measured number. Ship nothing that isn't measured.

---

## 1. What this project proves (and to whom)

| Reader | What they should see in 15 s / 1 h |
|---|---|
| Recruiter (15 s) | "Distributed training", "FSDP2", "checkpointing", "fault tolerance", one big ratio (e.g. 40× stall reduction), green CI badge |
| Staff infra engineer (1 h) | A correct crash-consistency protocol, resharding math for uneven FSDP shards, honest baselines against PyTorch DCP, a goodput model that matches the measurements, and a "when not to use this" section |

Skills it shows that turbo.cpp does not: multi-process / multi-rank programming, NCCL collectives and failure modes, storage and IO engineering, distributed state consistency, reliability math, and training-side PyTorch internals (DTensor, FSDP2, distributed checkpointing).

Target roles: pre-training infra, ML systems (training), and reliability-oriented ML platform roles.

---

## 2. Scope

### In scope (must ship)
1. Small, clean training harness: Llama-style decoder, FSDP2 (`fully_shard`), bf16 mixed precision, AdamW, cosine LR, optional `torch.compile`.
2. **Checkpointer** (the core): async, two-tier (GPU → pinned host → separate writer process → disk), crash-consistent, resharding on load, integrity-checked.
3. **Deterministic streaming data loader**: pre-tokenized shards, global order that doesn't depend on world size, O(1)-size resumable state, local shard cache.
4. **Fault-tolerance layer**: torchrun elastic restart, hang detection, automatic resume from latest *valid* checkpoint.
5. **Chaos harness**: scripted fault injection plus goodput accounting.
6. **Benchmarks and forensics**: baselines, nsys traces of the checkpoint step, reproducible `make bench-*` targets.
7. CPU-only CI (gloo backend, 2–4 processes) that runs the correctness suite on every push.

### Stretch (only after the must-ships are green)
- 2D parallelism (FSDP2 + tensor parallel via DTensor) and resharding across a TP-degree change.
- S3-compatible tier (MinIO) with async upload after the local write lands.
- Checkpointing in-memory to peer ranks' host RAM (fast recovery without disk).
- In-place recovery without a full restart (TorchFT-style), compared against restart-based recovery.

### Out of scope (say so in the README)
- Pipeline parallelism, MoE/expert parallelism, multi-node over InfiniBand.
- Building a training framework. The trainer is deliberately minimal; the infra is the product.

---

## 3. Architecture

```
               ┌──────────────────────── rank r (GPU) ────────────────────────┐
 train loop ──►│ step k ─► snapshot(): D2H copy on side stream into pinned     │
               │           buffers (pre-allocated, reused) ─► event.record()   │
               │ step k+1 continues;  only the snapshot time counts as stall δ │
               └────────────────────────────┬──────────────────────────────────┘
                                            │ shared memory handles + metadata
                                            ▼
               ┌──────────── writer process (per rank, spawned once) ─────────┐
               │ wait CUDA event ─► serialize shards ─► write tmp files ─►    │
               │ fsync ─► checksum ─► rename ─► report "rank r done"          │
               └────────────────────────────┬──────────────────────────────────┘
                                            ▼
               ┌──────────── coordinator (rank 0) ────────────────────────────┐
               │ all ranks done ─► write manifest.json (tmp+fsync+rename) ─►  │
               │ update LATEST pointer ─► retention (keep last K)             │
               └───────────────────────────────────────────────────────────────┘
```

### 3.1 Training harness (`phoenix/train/`)
- Model: Llama-style (RMSNorm, RoPE, SwiGLU, GQA). Configs: `tiny` (CI, ~10M params, CPU), `125m`, `350m`, `1b`, `3b`.
- FSDP2: `fully_shard` per transformer block plus the root; `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`.
- Fixed **global** batch size in tokens; `grad_accum = global_batch / (world_size × micro_batch)`, so the optimization is identical at any world size. This is what makes elastic resume meaningful.
- Per-step JSONL metrics: step, loss, grad-norm, tokens/s, step time, MFU, `ckpt_blocking_ms`, `batch_hash`.
- NVTX ranges around forward, backward, optimizer, and `ckpt/snapshot`.

Memory sanity check to put in the README: fp32 master params + grads + Adam m and v is about 16 B/param. A 3B model is about 48 GB of training state, or ~12 GB per GPU on 4 GPUs. The checkpoint (params + optimizer, fp32) is about 12 B/param, roughly **36 GB per node of pinned host RAM** for 3B. Check the rented node's RAM before choosing 3B.

### 3.2 Checkpointer (`phoenix/ckpt/`): the core of the project

**State captured:** model params (DTensor shards), optimizer state, LR scheduler, step, all RNG states (Python, NumPy, torch CPU, CUDA per rank), data loader state, and a config hash.

**Two-phase save protocol (crash consistency):**
1. *Snapshot* (blocking, on the training thread): wait for the optimizer step to finish, then issue `copy_(non_blocking=True)` from every local shard into **pre-allocated pinned host buffers** on a dedicated CUDA stream, and record an event. The stall δ is only the time until training can safely mutate parameters again, i.e. until the copy event completes. Measure both "launch only" and "copy complete".
2. *Persist* (async, in a **separate process** that doesn't hold the trainer's GIL): the buffers live in shared memory (`torch.Tensor.share_memory_()` on pinned buffers, or `/dev/shm`-backed). The writer writes `rank{r}.tmp`, calls `fsync`, computes a crc32/xxhash, then renames to `rank{r}.bin`.
3. *Commit*: rank 0 collects done-acks (a TCPStore key per rank), writes `manifest.json` atomically (tmp + fsync + rename + directory fsync), then advances `LATEST`. **A checkpoint exists only if its manifest exists.** Loaders ignore any directory without one.
4. *Backpressure*: if the previous persist hasn't finished when the next save is due, either skip the save or block. Make it configurable and log it. This shows up in the "when not to use this" section.

**On-disk format:**
- `manifest.json`: format version, step, world size and mesh at save time, config hash, and for every tensor its FQN, global shape, dtype, and a list of chunks `{rank, file, byte_offset, nbytes, global_offsets, local_shape, checksum}`.
- One `.bin` file per rank: tensors concatenated with 4 KiB alignment so loading can `mmap` (or later use O_DIRECT).

**Plan caching:** the first save computes the chunk layout (offsets, sizes, file assignment) with one collective. Later saves reuse it while shapes and mesh are unchanged, so a steady-state save needs **zero collectives** apart from the commit ack. Report planning time for the first save versus cached saves.

**Deduplication of replicated state:** with pure FSDP every shard is unique, but replicated tensors (HSDP replicas, scalar optimizer state such as `step`, anything not sharded) get written once. Assign the writer with worst-fit balancing (biggest tensor to the least-loaded rank) so rank 0 doesn't become the straggler. Measure per-rank bytes before and after.

**Load-time resharding (the hard part):**
- FSDP2 shards on dim 0 with an **uneven last shard**: when `dim0 % world_size != 0`, the trailing ranks get fewer rows (`torch.chunk` semantics). Each saved chunk is therefore a rectangle `[global_offsets, local_shape]` in the global tensor.
- On load with a new mesh, every rank computes its target rectangle for each tensor, intersects it with the saved chunks (rectangle intersection on dim 0, plus other dims for TP), and reads only the overlapping byte ranges.
- This has to work for: 4→2, 2→4, 4→3 (uneven!), and 1→4. Optimizer state follows the same layout as its parameter.
- Data loader state is world-size independent by design (see 3.3), so it needs no resharding.

**Integrity and retention:** verify checksums on load. If the latest checkpoint is corrupt or incomplete, fall back to the previous one and log the reason. Keep the last K (default 3); delete older ones only after the newer manifest is committed.

### 3.3 Deterministic streaming data loader (`phoenix/data/`)

**Offline prep (`make data`):** tokenize a fixed slice of a public corpus (e.g. a FineWeb-Edu sample, ~0.5–2B tokens) into shards of about 128 MB each. Each shard is a flat `uint16/uint32` token array plus an index of sequence offsets. A dataset manifest records shard names, sizes, sample counts and sha256s.

**Global order that doesn't depend on world size:**
- Sample space: N fixed-length sequences (seq_len tokens, packed).
- `order(epoch) = permutation(N, seed=hash(seed, epoch))`. Use a two-level shuffle (shuffle shard order, then shuffle within blocks of a few shards) so the access pattern stays cache-friendly.
- Global batch at step `s` = `order[s·B : (s+1)·B]` (B = global batch in sequences). Rank `r` of `W` takes positions `[r·B/W, (r+1)·B/W)`, then splits them into micro-batches.
- So **the set of samples in global step s is the same for any W**. Only who computes which part changes.

**Resumable state:** `{epoch, samples_consumed}`, two integers, stored in the checkpoint. Resume seeks directly; no replay or re-downloading of consumed data.

**Shard cache:** local LRU cache with a byte limit (`cache_limit`), prefetching the next K shards in a background thread. Remote source optional (local dir by default, S3/MinIO in the stretch). Report the cache hit rate.

**Proof hook:** every step logs `batch_hash = xxhash(sorted global sample ids)`. The elastic determinism test compares these hashes across runs.

### 3.4 Fault tolerance (`phoenix/ft/`)
- Launch with `torchrun --nnodes=1 --nproc-per-node=W --max-restarts=M --rdzv-backend=c10d`. When a rank dies, the whole worker group restarts and resumes from `LATEST`.
- **Hang detection:** NCCL collective timeout (process-group `timeout`, async error handling enabled) plus a heartbeat: each rank bumps a TCPStore key every step, and a watchdog thread on rank 0 aborts the group if any rank is silent for longer than T.
- **Elastic world-size change:** a supervisor script (`phoenix-run`) can relaunch with a different `--nproc-per-node` after a "permanent" failure. Resharding (3.2) makes that work.
- **Restart-time breakdown** logged on every recovery: process spawn, rendezvous, NCCL init, checkpoint read, reshard, data-loader seek, first-step warmup (`torch.compile` recompile!). Together these are R.

### 3.5 Chaos harness (`phoenix/chaos/`)
Fault types, each a CLI flag with a seed:

| Fault | How it's injected | What must happen |
|---|---|---|
| Rank crash | `SIGKILL` a random rank at a random time | group restart, resume from the last committed checkpoint |
| Rank hang | `SIGSTOP` a rank (simulated NCCL hang) | watchdog/NCCL timeout fires within T, restart |
| Writer crash mid-persist | kill the writer process at a random byte offset | partial checkpoint ignored (no manifest), previous one used |
| Corrupt shard | flip bytes in a committed `.bin` | checksum fails, fall back to K−1 |
| Disk full | small tmpfs quota for the checkpoint dir | save fails cleanly, training continues, alert logged |
| Lost GPU | relaunch with W−1 (or W/2) | reshard on load, same batch hashes |

Failure arrivals follow a Poisson process with a configurable MTBF (compressed time, e.g. one failure every 5–15 minutes).

**Goodput accounting:** `goodput = Σ(time of steps that were not lost) / wall time`. Lost work = steps computed after the last committed checkpoint before a failure. Compare against the model `T_opt = sqrt(2·δ·MTBF)` and the expected overhead `≈ δ/T + T/(2·MTBF) + R/MTBF`.

---

## 4. Correctness test suite (what makes it credible)

All of these run on CPU with gloo in CI (`tiny` config, 2–4 processes), and on GPU before publishing.

1. **Bitwise resume (same world size):** run N steps straight vs. k steps → kill → resume → N. Final params and per-step losses must be **bitwise identical** (deterministic algorithms on, fixed seeds, all RNG state restored). This is the single most convincing test.
2. **Reshard round-trip:** save at W, load at W' for all (W, W') in {1,2,3,4}², including uneven splits. Reconstructed full tensors must equal the originals exactly.
3. **Elastic equivalence (different world size):** a 4→2 resume reads identical `batch_hash` sequences (100% match). Losses match within a stated tolerance (reduction order changes with W, so bitwise isn't possible; explain why in the README).
4. **Crash consistency (property test):** 200 random kill points during persist. The loader never returns a partial checkpoint and always lands on the latest committed one.
5. **Checksum and fallback:** a corrupted shard is detected, and the fallback works.
6. **Data loader:** order is a true permutation (no dupes or drops per epoch), resume at any `samples_consumed` matches the uninterrupted stream, and the cache respects `cache_limit`.
7. **Format stability:** golden checkpoint fixture from v0.1 still loads (versioned format).

CI: GitHub Actions, `uv` lockfile, `pytest -n auto`, ruff, mypy on `phoenix/ckpt`. Badge in the README.

---

## 5. Experiments (tables and plots to fill in)

Pin exactly: GPU SKU, driver, CUDA, PyTorch version, disk type, and measured disk write bandwidth (`fio` sequential write) for every number.

### E1. Checkpoint stall vs. baselines (the headline)
Models 125M / 1B / 3B on 4× A100 80GB.

| Method | Blocking stall δ | Time to durable | Step-time dip during persist | Peak host RAM | Effective GB/s (% of fio) |
|---|---|---|---|---|---|
| `torch.save` (gather full state on rank 0) | | | | | |
| DCP `save` (sync) | | | | | |
| DCP `async_save` (default thread-based) | | | | | |
| DCP `async_save`, process-based (if the pinned PyTorch version has it) | | | | | |
| **phoenix (no plan cache)** | | | | | |
| **phoenix (full)** | | | | | |

Plot: δ vs. model size (log-log) for each method. Include an nsys timeline screenshot showing training kernels running uninterrupted while the writer process does IO.

*Be fair:* DCP is the real baseline. If DCP's process-based async is close to yours, say so and show where yours differs (plan caching, dedup balancing, resharding of uneven shards, crash protocol). An honest "within 10% of DCP plus features X, Y" beats a cherry-picked 50×.

### E2. Ablation ladder
Start from sync save and turn on one at a time: pinned buffers → side-stream copy → separate writer process → plan caching → dedup balancing. Report δ and time-to-durable after each.

### E3. Restart overhead R
Stacked bar per phase (spawn, rendezvous, NCCL init, read, reshard, data seek, warmup/compile) for 125M / 1B / 3B, same-W vs. resharded resume.

### E4. Goodput under chaos
Fix MTBF (e.g. 10 min compressed) and sweep the checkpoint interval T. Plot measured goodput vs. T with the Young/Daly curve overlaid and T_opt marked. Run it for both phoenix and DCP-sync: smaller δ moves the optimum left and raises the peak. **This plot is the interview centerpiece.**

### E5. Elastic determinism
Loss curve overlay: uninterrupted 4-GPU run vs. run killed at step k and resumed on 2 GPUs. Annotate the kill point. Report the batch-hash match rate (target 100%) and the max |Δloss|.

### E6. Data loader
Samples/s from the loader alone vs. what training consumes (prove it's never the bottleneck), cache hit rate vs. `cache_limit`, and resume seek time (should be roughly constant regardless of how far into the epoch).

### E7. When not to use this (required section)
Measure and state the boundaries, for example:
- Small models (≤ ~125M): `torch.save` already takes under a second, and the extra machinery isn't worth it.
- Host RAM: pinned staging needs about checkpoint-size per node; show what happens when RAM is short (fall back to chunked staging, with a higher δ).
- Slow storage: when time-to-durable > interval, backpressure kicks in and effective δ rises. Show the curve.

---

## 6. Hardware and budget plan

| Phase | Where | Cost (estimate; check current prices) |
|---|---|---|
| Harness, checkpointer, loader, all correctness tests | Laptop CPU, gloo, `tiny` config | ₹0. **No GPU test suites on the laptop** (one froze it). |
| GPU bring-up, nsys traces, 125M runs | 1× rented GPU (RTX 4090 / A100), ~15–20 h | ~$7–25 |
| Final E1–E5 runs | 4× A100 80GB SXM, root-SSH VM, one 6–8 h session with a scripted run list | ~$35–50 |
| Optional 8-GPU confirmation | 8× H100, 2–3 h | ~$65–100 (skip unless free credits) |

Rules for paid time:
- Everything is scripted in advance (`make bench-all` writes results to `results/<run-id>/`), so no thinking happens on the meter.
- Do a 5-minute smoke run first: nsys works, disk is measured with `fio`, RAM is enough for the chosen model.
- Run the checkpoint dir on local NVMe and record which disk it was.

---

## 7. Repo layout

```
phoenix-train/
  README.md                 # headline claim, results tables, plots, "when not to use"
  DESIGN.md                 # protocol, format, resharding math, failure model
  POSTMORTEM.md             # what broke during development and why (real bugs)
  phoenix/
    train/   model.py  trainer.py  config.py  metrics.py
    ckpt/    snapshot.py  writer.py  manifest.py  plan.py  reshard.py  integrity.py
    data/    prep.py  shards.py  order.py  loader.py  cache.py
    ft/      supervisor.py  watchdog.py  heartbeat.py
    chaos/   inject.py  scenarios.py  goodput.py
  bench/     e1_stall.py ... e6_loader.py   plot.py
  tests/     test_resume_bitwise.py  test_reshard.py  test_crash_consistency.py ...
  configs/   tiny.yaml  125m.yaml  1b.yaml  3b.yaml
  results/   <pinned env>/<run-id>/*.jsonl, *.nsys-rep (or links), plots
  Makefile   # make test | data | bench-e1 ... | bench-all | plots
  .github/workflows/ci.yml
```

---

## 8. Milestones (8 weeks at ~15 h/week)

| Week | Deliverable | Done when |
|---|---|---|
| 1 | Trainer (`tiny`, FSDP2 on gloo), JSONL metrics, CI skeleton | 2-process CPU run converges, CI green |
| 2 | Data prep + deterministic loader + batch hashes | loader tests pass; resume-at-any-point test passes |
| 3 | Sync checkpointer: manifest, format, two-phase commit, RNG/loader state | **bitwise resume test passes** |
| 4 | Resharding (uneven shards, all W→W' pairs) | reshard property tests pass |
| 5 | Async: pinned staging, side stream, writer process, plan cache, dedup | crash-consistency property test passes; 1× GPU nsys trace shows overlap |
| 6 | Fault tolerance + chaos harness + goodput accounting | 30-min CPU chaos run recovers from every fault type |
| 7 | Paid 4× A100 session: E1–E5 | `results/` filled, plots generated |
| 8 | README, DESIGN.md, POSTMORTEM.md, blog post, posts | README headline uses only measured numbers |

Cut line if time runs short: drop TP, S3, and E6. Never drop the bitwise-resume test, E1, or E4.

---

## 9. Resume bullets (fill brackets only with measured numbers)

**phoenix-train: fault-tolerant distributed training infrastructure** (PyTorch FSDP2, DTensor, NCCL, CUDA streams)
- Built an async checkpointer for FSDP2 (pinned-host staging on a side CUDA stream, a separate writer process outside the GIL, cached save plans) that cut the blocking stall for a [3B] model on 4× A100 from [X] s (PyTorch DCP sync) to [Y] s ([X/Y]×).
- Designed a crash-consistent two-phase commit with per-shard checksums; survived [200] random writer kills with no corrupt resumes, and added load-time resharding of uneven FSDP shards, so a run saved on 4 GPUs resumes on 2 or 3 with no offline conversion.
- Built a streaming data loader whose global order doesn't depend on world size, with 2-integer resumable state; resumes after kills reproduce [100%] of per-step batch hashes and bitwise-identical losses at a fixed world size.
- Built a chaos harness (SIGKILL, hangs, disk faults, GPU loss) and goodput model: measured [Z]% goodput at a [10]-min MTBF, within [n] points of the Young/Daly optimum; the restart breakdown showed [compile warmup] dominating R, cut by [...].

Pick 2–3 of these for a one-page resume; keep the rest for the project page.

---

## 10. Interview talk track (prepare answers before publishing)

1. Walk me through what happens between "save requested" and "checkpoint is durable". Where exactly does the stall end?
2. Why a process instead of a thread for the writer? What does the GIL actually block here?
3. How do you know a checkpoint is complete if the node dies mid-write? (manifest-last, fsync ordering, directory fsync)
4. FSDP2 shards dim 0 of a [50257, 2048] embedding over 3 ranks. What does each rank hold, and how do you load it on 4?
5. Why can't the 4→2 resume be bitwise identical, and what did you prove instead?
6. Derive Young/Daly. What happens to T_opt when δ drops 40×? Did your measurements agree, and if not, why?
7. What dominated restart time, and what would you do at 10,000 GPUs? (in-place recovery, peer-RAM checkpoints, avoiding a full restart)
8. Where does your design lose to plain DCP? (the "when not to use" answers)
9. What was the hardest bug? (POSTMORTEM.md: have one real story, e.g. a pinned-buffer reuse race or an RNG state you forgot.)

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| DCP's built-in async (process-based) already matches you on δ | Lead with what DCP doesn't do or show (crash-test evidence, resharding of uneven shards with proofs, goodput study, deterministic data). State the comparison honestly. |
| Pinned host RAM too small on the rented node | Check RAM in the smoke run; chunked staging fallback; drop to 1B. |
| Bitwise resume breaks from nondeterministic kernels | `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG`, no compile in that test; document which ops forced it. |
| Paid GPU time wasted debugging | Everything correctness-related passes on CPU first; scripted run list; smoke run first. |
| Scope creep (TP, S3, multi-node) | Section 8 cut line. |
| Looks AI-generated / unverified | Real nsys traces, raw JSONL results committed, POSTMORTEM with real bugs, exact version pins, one-command reproduction. |

---

## 12. Definition of "resume-ready"

- [ ] README opens with one measured headline claim plus a link to the raw results
- [ ] CI badge green; `make test` passes on a clean clone on CPU
- [ ] Bitwise-resume, reshard, and crash-consistency tests in CI
- [ ] E1, E4, E5 plots in the README; E2/E3 in DESIGN.md
- [ ] nsys screenshot of the checkpoint step showing overlap
- [ ] Versions, hardware, and disk bandwidth pinned next to every table
- [ ] "When not to use this" section with measured boundaries
- [ ] DESIGN.md (protocol and resharding math) and POSTMORTEM.md written
- [ ] Blog post plus LinkedIn/X posts drafted (Murat), shared in GPU MODE / r/MachineLearning only after the README is final

