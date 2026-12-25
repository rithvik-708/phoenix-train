# phoenix-train design

Sections fill in as each week lands. Week 2: the data path. Week 3: the synchronous checkpointer.
Week 4: load-time resharding.

## 1. Data: deterministic streaming loader

### 1.1 On-disk format (`phoenix/data/shards.py`)

```
data/<name>/
  shard_00000.bin       flat token array; uint16 when vocab <= 65536 else uint32; mmap-able
  shard_00000.idx.npy   uint64 offsets where documents start (within the shard)
  manifest.json         format/version, tokenizer, vocab, eos, dtype, per-shard
                        {name, ntokens, ndocs, nbytes, sha256}, dataset_id, source provenance
```

- Every file is written tmp → fsync → rename, and the manifest goes last. **A dataset exists only
  if its manifest exists**: the same rule the checkpoint format will use in week 3.
- `dataset_id` = sha256 over the shard hashes, in order. It goes into the loader state, so a
  resume against different data fails loudly instead of silently reading other samples.
- Documents are packed back to back with EOS between them. A **sample** is a fixed window of
  `seq_len + 1` tokens inside one shard (inputs plus shifted targets). Windows never cross shards,
  so every sample lives in exactly one file. The sample count, `(ntokens − 1) // seq_len` per
  shard, is derived at load time, so one dataset serves `tiny` (128) and the GPU configs (2048).
- Real corpus: FineWeb-Edu `sample-10BT`, streamed in its fixed file order, GPT-2 BPE via
  tiktoken (vocab 50257, EOS 50256: fits uint16, so a 128 MB shard holds 64M tokens). Prep is
  deterministic: independent 2M-token runs produced the same `dataset_id`. The manifest pins
  the HF dataset commit (`revision`) plus the tiktoken and datasets versions, since stream order
  is only reproducible for a fixed revision.

### 1.2 Global order (`phoenix/data/order.py`)

The data is one infinite stream: epoch 0's permutation, then epoch 1's, and so on. Global step
`s` reads stream positions `[s·B, (s+1)·B)` (B = global batch in sequences), so batches may
straddle epochs and nothing is dropped or duplicated even when `N mod B ≠ 0`. Rank `r` of `W`
takes positions `[r·B/W, (r+1)·B/W)` of that batch. **The set of samples in step s is the same
for every W.** Only who computes which part changes.

Two-level shuffle, per epoch `e`:
1. Permute the shard order: Fisher–Yates driven by splitmix64, keyed on `(seed, e)`. O(S).
2. Group consecutive shards into blocks of `block_shards`.
3. Permute the samples inside block `b` with a **keyed Feistel network** on `[0, n_b)`:
   6 balanced rounds over `2^bits ≥ n_b` with a splitmix64 round function, plus cycle-walking
   (re-apply until the value lands in range; expected < 4 applications).

Why Feistel instead of `np.random.permutation`:
- **O(1) seek.** Position → sample id is computed directly: find the block with a binary search
  over block offsets (O(log S), built once per epoch in O(S)), then one Feistel evaluation.
  Nothing of size N is ever materialized. The test suite seeks to epoch 7 of a 10¹²-sample stream.
- **Stable across library versions.** It's pure 64-bit integer arithmetic. NumPy doesn't guarantee
  its Generator streams across releases, and the order is effectively part of the checkpoint
  format (a resume must read the same samples). A golden test pins the first ids.

Cache friendliness: positions in block `b` only touch the `block_shards` shards of block `b`, so
the working set at any moment is one block (two when a batch straddles a block boundary).

### 1.3 Resumable state (`phoenix/data/loader.py`)

`{epoch, samples_consumed}`: two integers. For validation they travel with `{version, seed,
seq_len, dataset_id}`, and a mismatch on any of those is rejected. Resume sets the stream position
and reads from there: no replay and no re-reading. Because the state doesn't mention W, a
checkpoint taken at W=2 resumes at W=3 (tested).

`batch_hash = xxh64(sorted global sample ids)` is logged every step. The elastic test (§3.4)
compares these sequences across a W change: 100% match.

### 1.4 Shard cache (`phoenix/data/cache.py`)

For a slow or remote source (a network mount today, S3/MinIO in the stretch goal). Without
`cache_dir` the loader mmaps the source directly.

- **Byte limit is a hard invariant.** Space is *reserved* before a copy starts, evicting
  least-recently-used shards that aren't protected (protected = the current block plus this
  batch's shards). Reserved plus resident bytes never exceed the limit. Tested over 3 epochs with
  evictions on every block, checking both the accounting and the bytes actually on disk.
- **Atomic, verified fills**: copy to `.part` while hashing, compare sha256 against the manifest,
  then rename. Every file the cache writes is complete and verified.
- **Namespaced by content**: `cache_dir/<dataset_id>/rank{r}`. Two datasets can share shard
  names *and* sizes (any two synthetic seeds, or a re-prepped corpus), and `batch_hash` covers
  sample ids, not tokens. Without the namespace, a reused cache dir would silently serve the old
  dataset's tokens. Tested: the test fails with the namespace removed and passes with it.
- **Restart**: files of the right name and size inside the dataset's own namespace are adopted
  without re-hashing (they only got there through a verified rename). `.part` files and strangers
  are deleted. If something outside phoenix may have modified the cache, wipe it or run
  `verify_dataset` on the source.
- **Prefetch**: one background thread fetches the current block and then the next
  `prefetch_blocks` blocks, in stream order. The window is a priority list: fetching a later
  shard may evict only shards outside the window and outside the current batch, never an
  earlier shard of the window.
- **Stats are per shard load**, not per read: each time a shard enters the cache, its first use
  counts as a *hit* (prefetched or adopted in time), a *wait* (prefetch still in flight) or a
  *miss* (fetched synchronously on the training path). Later reads during the same residency are
  *reuses* and are excluded, since per-read counting pins the hit rate near 1.0 by construction.
- **Floor**: `limit ≥ (1 + max(1, prefetch_blocks)) × block_shards × largest shard`. Below that,
  the loader refuses to start rather than thrash.
- **One cache per rank** (`cache_dir/rank{r}`, the node limit split W ways). Ranks never evict
  each other's files. A shared per-node cache would hold one copy instead of W, but needs
  cross-process eviction. Not worth it before the remote tier exists.

### 1.5 Measured (laptop, CPU; not a published claim)

`bench/e6_loader.py`, `tiny` dataset (8 shards, 4M tokens), seq_len 128, B = 24:
- Loader alone: ~161–167k samples/s (~21M tokens/s), against ~13 samples/s consumed by `tiny`
  training on 2 CPU ranks. The loader is not the bottleneck by four orders of magnitude.
- Resume seek + first batch: 0.40–0.57 ms whether the resume lands at 0%, 50% or 99.9% of
  epoch 0 or in the middle of epoch 5.
- Cache, 64-shard synthetic set, 3 epochs, local-disk "remote" (hit rate per shard load):

  | cache limit | shards held | hit rate | sync misses | evictions |
  |---|---|---|---|---|
  | 1.0× floor | 8 | 0.98 | 4 | 193 |
  | 1.5× floor | 12 | 0.98 | 4 | 188 |
  | 2.0× floor | 16 | 0.98 | 4 | 181 |
  | 4.0× floor | 32 | 0.98 | 4 | 147 |
  | 8.0× floor | 64 (all) | 0.95 | 4 | 14 |

  The 4 misses in every row are the cold first block. The floor is enough: before the prefetch
  priority fix (POSTMORTEM, 2026-12-25) the 1.0× row had 38 misses and a 0.80 hit rate. At 8×
  the rate dips only because
  little is evicted, so there are fewer loads to divide those 4 cold misses by. Peak bytes stayed
  within the limit in every row. With a local source, prefetch always finished in time
  (0 waits); a slow remote source will show waits.

## 2. Checkpointer (synchronous, week 3)

Code: `phoenix/ckpt/`. Spec: [SPEC §3.2](docs/SPEC.md).

### 2.1 What is saved

| State | Where | Form |
|---|---|---|
| Parameters, persistent buffers | `model/<fqn>` | tensor chunks |
| Optimizer state | `optim/<param fqn>/<key>` (`exp_avg`, `exp_avg_sq`, `step`) | tensor chunks |
| Optimizer hyper-parameters per group, incl. the scheduled `lr` | `state.optimizer.param_groups` (params listed by FQN) | JSON |
| LR scheduler | `state.scheduler` | JSON |
| Step, loader `{epoch, samples_consumed}`, full config | `state` | JSON |
| Python / NumPy / torch (and CUDA) RNG, per rank | `ranks[r].rng` | JSON (torch state base64) |

Nothing is pickled, so loading a checkpoint never runs code. Optimizer state is keyed by the
parameter's FQN, never by index or `id()`, so it survives a model rebuilt in another process.

Observed on torch 2.16 (FSDP2, W=3): Adam's `exp_avg`/`exp_avg_sq` are DTensors with the
parameter's `Shard(0)` placement; `step` is a plain 0-dim fp32 CPU tensor, the same on every rank.
So moments are sharded like their parameter, and `step` is replicated: one rank writes it (rank 0
in week 3; since week 5 the least-loaded rank, §4.4).

Two things that would silently break bitwise resume, both covered:
- `LambdaLR.load_state_dict` restores the scheduler's counters but **not** `param_groups["lr"]`,
  so the first resumed step would run at a fresh scheduler's lr. The param groups are restored
  explicitly from the checkpoint.
- An optimizer that hasn't stepped has no state. Loading rebuilds `opt.state` from the checkpoint
  (cleared first, never merged), so a step-0 checkpoint loads as "no optimizer state".

### 2.2 Format (version 1)

```
<root>/LATEST                  "step_00000020" (a hint; not trusted on load)
<root>/step_00000020/rank{r}.bin
<root>/step_00000020/manifest.json   <- written last: the checkpoint exists iff this exists
```

A rank file is its chunks back to back, each at a 4 KiB-aligned offset (mmap / O_DIRECT later).
Per tensor the manifest has `global_shape`, `dtype`, `placement` (`shard0` | `replicate`) and
chunks `{rank, file, byte_offset, nbytes, global_offsets, local_shape, checksum}`. A chunk is
the rectangle `[global_offsets, global_offsets + local_shape)` of the global tensor; for FSDP2
that's rows `[min(r·⌈n/W⌉, n), min((r+1)·⌈n/W⌉, n))`, and zero-row chunks are written as
`nbytes = 0` (tested: dim0 = 2 at W = 3 gives rows `[1, 1, 0]`). Snapshot checks each local shard
against this formula, so an FSDP2 change to its sharding fails loudly at save time. The rectangles
are what week 4 needs to load at another W; the format won't change for it.

### 2.3 Commit protocol

```
all ranks: snapshot (copy writable local shards to host)
rank 0:    remove any leftover dir at this step; mkdir          -- barrier
all ranks: write rank{r}.bin.tmp, fsync, rename -> rank{r}.bin, fsync dir
all ranks: all_gather chunk tables + checksums + RNG to rank 0
rank 0:    manifest.json (tmp, fsync, rename, dir fsync)       <- COMMIT
rank 0:    LATEST (same), then retention                        -- barrier
```

- **Commit point = the manifest rename.** Tested by crashing a process (`os._exit`) at each of
  five named points (`after_rank_tmp`, `after_rank_file`, `before_manifest`, `after_manifest`,
  `after_latest`): load lands on the new checkpoint iff the crash came after the manifest rename,
  and the next save succeeds over whatever was left.
- **Load scans, it doesn't trust LATEST.** A crash between the manifest and LATEST leaves LATEST
  one save behind; the scan still finds the committed checkpoint.
- **Load verifies before it touches anything.** Every rank reads and checksums all of its chunks
  into memory, then one `all_reduce(MIN)` decides. If any rank failed, all ranks skip to the
  previous checkpoint together, and the reason is logged and returned (tested at W=2 with only
  `rank1.bin` corrupted: both ranks land on the previous step; rank 0 reports "another rank
  failed"). Any exception while reading becomes a fallback reason, never an escape that would
  leave the other ranks waiting in the all-reduce. If none is usable, the model and optimizer
  are untouched.
- **Mismatches are errors, not fallbacks.** A different config hash, or a model whose tensor names,
  global shapes or dtypes differ from the checkpoint, raises: falling back would silently resume
  older state. A different world size is not a mismatch: it reshards (§3). `ckpt.every`/`ckpt.keep` and
  `data.path` are excluded from the config hash, like the cache settings, so a run can move its
  dataset (the loader state's `dataset_id` still refuses different data).
- **Retention** runs after the commit and never deletes the checkpoint just committed. It keeps
  that one plus the K−1 newest committed checkpoints *older* than it. Step dirs *newer* than it
  are an abandoned timeline (a resume from an older step, or `--resume none` into a used root):
  they're removed with a log line, since a later auto-resume would otherwise jump to them.
  Incomplete dirs are crash leftovers and are removed. (The first version ranked by step number
  alone and would delete the checkpoint it had just written; see POSTMORTEM.)
- **Re-saving a step that exists.** An incomplete dir is deleted. A committed one is renamed to
  `.replaced-step_…` (loaders stop seeing it) and deleted only after the new manifest commits.

Week 5 replaces snapshot with pinned buffers on a side stream and moves persist into a writer
process; the all_gather becomes per-rank TCPStore acks once the chunk plan is cached.

### 2.4 Bitwise resume

`tests/test_ckpt_resume.py`, W = 2 and W = 3 (uneven shards): a reference run trains 9 steps. A
second run checkpoints at step 3 (inside the 5-step warmup, so lr changes every step), trains to
step 5 and `os._exit`s. Fresh processes resume and train to 9. Losses at steps 4–9 are equal
as floats, and every parameter and every optimizer tensor is `torch.equal` to the reference.

The test discriminates. Breaking one restore at a time (W=2):

| Restore skipped | Losses equal | Params equal |
|---|---|---|
| optimizer state | no (from step 5) | no |
| param-group lr | no (from step 5) | no |
| scheduler | no (later steps) | no |
| loader position | no (from step 4) | no |
| RNG | yes | yes |

RNG doesn't show because the model draws no random numbers while training (no dropout). It has
its own test: save, draw, load, draw again, compare (Python, NumPy, torch).

`make resume-demo` does the same through the real CLI: `torchrun` with 2 ranks, `SIGKILL` after
step 25 with checkpoints every 10 steps, restart with `--resume auto` (the default). It resumes from
step 20, and all 30 logged steps match the uninterrupted run in loss and `batch_hash`.
`metrics.jsonl` is append-only: a resumed run re-logs the steps after its checkpoint (the last
record per step wins), and a SIGKILL can leave a torn last line, which readers skip.

### 2.5 Measured (laptop CPU, synchronous; not a published claim)

`tiny` (10.0M params) at W=2: one checkpoint is 116 MB (params + Adam moments, fp32, ~12 B/param).
A synchronous save blocks for 340–440 ms (`ckpt_blocking_ms`); load including verification is
60–140 ms. These numbers are the "before" for week 5's async path (§4.5: 14 ms).

### 2.6 Known limits

- **One writer per checkpoint root.** Nothing stops two jobs that share a root from interleaving
  saves (see POSTMORTEM 2026-12-25). Week 6's launcher will take a lock.
- Load reads this rank's whole state into memory before applying it (2× host memory for that
  rank's shard). Not yet measured at GPU sizes.
- Resharding reads whole overlapping chunks, not only the overlapping rows: up to W′× the
  checkpoint in total when loading a W = 1 checkpoint (§3.3).

## 3. Load-time resharding (week 4)

Code: `phoenix/ckpt/reshard.py` (planner), `Checkpointer._targets` / `_read_rank` (reader).
Every load goes through the same path: a same-W load is the special case where each target is
exactly one saved chunk, so the week-3 bitwise test exercises the resharding reader too.

### 3.1 The math

FSDP2 shards dim 0 with `torch.chunk` semantics: at world size W, rank r holds rows
`[min(r·⌈n/W⌉, n), min((r+1)·⌈n/W⌉, n))`. That's checked against `torch.chunk` for n ≤ 29 and
W ≤ 5, including empty trailing shards. A saved tensor is a set of chunks that must tile dim 0
exactly once. `sorted_chunks` checks for no gaps, no overlaps, row bytes × rows = `nbytes`, and
full trailing dims, so a malformed chunk table is a fallback reason, never a wrong tensor. (A
manifest missing a tensor's `global_shape` or `dtype` raises instead, on every rank together.)

A target at the new W is a row range. Planning is interval intersection: for each saved chunk
`[c0, c1)` and target `[s, s+rows)`, copy rows `[max(s, c0), min(s+rows, c1))`. Rows are
contiguous bytes in row-major order, so each op is one byte range. Targets come from the live
tensors (the same `rectangle()` the saver uses), so the reader never re-derives FSDP2's layout.
Optimizer tensors with their parameter's global shape (`exp_avg`, `exp_avg_sq`) take the
parameter's target; anything else (AdamW's 0-dim `step`) loads whole on every rank.

### 3.2 What else changes with W

- **RNG:** per-rank streams don't map onto a different set of ranks. At W′ = W they're restored
  exactly; at W′ ≠ W each rank reseeds from `sha256(seed, step, rank)` (tested: deterministic and
  different per rank), and rank 0 logs it. Training
  here draws no random numbers, so this doesn't affect results; it would matter for dropout.
- **Data:** nothing. The loader state is two integers that don't mention W (§1.3).
- **grad_accum** = global batch / (W′ × micro-batch); the global batch and so the optimization are
  unchanged (§3.1 of SPEC).
- Every check that could fail on only one rank (missing RNG entry for a new rank, shape
  mismatches) happens before the ranks agree to load, so one rank can't strand the others.

### 3.3 Integrity vs. ranged reads (a deliberate deviation from SPEC §3.2)

SPEC says to read only the overlapping byte ranges. A chunk's checksum covers the whole chunk, so
a partial read can't be verified. I chose to **read each overlapping chunk whole, verify it, then
slice**, and not to load unverified bytes. The cost is read amplification: total bytes read
over all ranks ÷ the checkpoint size. Measured on the `tiny` checkpoint (114 MiB, page-cached),
all 16 pairs:

| Saved W ↓ / load W′ → | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| **1** | 1.00× | 2.00× | 3.00× | **4.00×** |
| **2** | 1.00× | 1.00× | 2.00× | 2.00× |
| **3** | 1.00× | 1.33× | 1.00× | 2.00× |
| **4** | 1.00× | 1.00× | 1.50× | 1.00× |

It's 1× exactly when every saved chunk falls inside one target (W′ divides W). Otherwise a chunk
is read by every rank it overlaps. The worst case is a W = 1 checkpoint: one chunk per tensor, so
every one of W′ ranks reads the whole state (W′×). Per rank, the most any rank reads is one
saved shard per tensor more than it needs: 114 MiB (the full state) for 1 → W′ and for the middle
rank of 2 → 3.

If E3 (restart overhead) shows read time matters on GPU, the fix is per-block checksums inside
each chunk (e.g. one per 4 MiB): an additive manifest field a reader uses when present, which
brings every pair close to 1×. Not done now: it changes the format for a cost not yet measured
where it matters.

### 3.4 Tests

- **Planner property test** (`tests/test_reshard_plan.py`, 200 random cases): for random n
  (including 1, 2, n < W, n % W ≠ 0) and W, W′ ∈ [1, 8], the ops fill every target row exactly once
  with the right global row, and the targets together cover [0, n). Bad tilings are rejected.
- **Round trip, all 16 (W, W′) ∈ {1,2,3,4}²** (`tests/test_reshard_roundtrip.py`, SPEC §4.2): a
  3-layer FSDP2 model with dim 0 of 10, 2 (zero-row shards at W ≥ 3) and 350 (uneven), trained 3
  AdamW steps, saved at W, loaded at W′ into a differently initialised model with empty optimizer
  state. Every parameter and every optimizer tensor's `full_tensor()` is `torch.equal` to the
  original. At W′ = W, bytes read == bytes needed.
- **Discriminates:** an injected off-by-one in the source row makes 3 of the 4 load sizes fail
  (W′ = 1 never starts a target mid-chunk, so it can't see this bug) and 94 of 206 planner cases.
- **Elastic resume** (`tests/test_elastic_resume.py`, SPEC §4.3) through the Trainer: 4 → 2 and
  2 → 3, checkpoint at step 4, kill at 6, resume at the other W to step 10. `batch_hash` matches
  the uninterrupted run on every step. Max |Δloss|: 9.5e-7 (4 → 2) and 4.8e-7 (2 → 3), on losses of
  about 7, so 1–2 fp32 ulps; the test allows 2e-5. Not bitwise, because the reduce-scatter's
  summation order changes with W (the same reason as week 1's W-equivalence test).
- `make elastic-demo`: the real CLI, 4 ranks, SIGKILL after step 25, resume on 2 ranks from
  step 20. batch_hash 30/30, max |Δloss| 4.8e-7.

## 4. Async checkpointing (week 5)

Code: `phoenix/ckpt/async_ckpt.py` (trainer side), `phoenix/ckpt/writer.py` (writer process),
`phoenix/ckpt/commit.py` (manifest, publish, retention; shared with the sync path). Same on-disk
format v1 and the same load path as §2–3: an async checkpoint and a sync one are byte-identical
(`test_round_trip_matches_sync_format`). `ckpt.mode: async` is the default; `sync` stays as the
baseline for the week-7 ablation.

### 4.1 What blocks the training loop

`save()` on the training thread:

1. **Backpressure.** At most one save is in flight per rank, because the staging buffer is reused.
   `ckpt.backpressure: block` waits for this rank's previous save (counted in `wait_ms` and in
   the stall). `skip` drops the save instead, but the decision must be the same on every rank (a
   save written by some ranks can never commit), so skip mode costs one scalar all-reduce per
   save. Block mode runs **no collective per save**.
2. **Plan.** This rank's file layout: which chunks it writes, at which 4 KiB-aligned offset. It
   is recomputed only when a tensor's shape, dtype or writer changes, which never happens at a
   fixed world size.
3. **Snapshot.** Copy every chunk into the staging buffer at its file offset. RNG, scheduler,
   optimizer hyper-parameters, loader position and config are captured here too, as JSON, so a
   save describes one instant even though it is written later. On a GPU the copies are
   `non_blocking` on a side stream into a page-locked buffer, and `save()` returns after the
   copy event completes (written, not exercised: §4.6).
4. Hand the save to the writer (one JSON line on a pipe) and return.

`ckpt_blocking_ms` in the metrics is all of the above. When a save commits, the next step's
record carries `ckpt_committed_step` and `ckpt_durable_ms` (snapshot to commit).

### 4.2 The writer process

One per rank, started on the first save and reused (`python -m phoenix.ckpt.writer`):

- **Never imports torch** (tested). It starts in 32–73 ms and has ~9 MB of its own memory; it holds
  no CUDA context and doesn't share the trainer's GIL. It is a `subprocess`, not a
  `multiprocessing` child, because a spawn-mode child re-imports the parent's `__main__`, which
  for the trainer is `phoenix.train.trainer`, and that imports torch.
- **Staging buffer**: a `/dev/shm` file that the trainer creates and unlinks at once, then maps;
  the writer receives the descriptor through `pass_fds`. Nothing is left in `/dev/shm` after
  any exit, SIGKILL included (tested). The buffer is laid out like the `.bin` file, so persisting
  is one sequential write plus an xxh64 per chunk.
- **Dies with the trainer**: `PR_SET_PDEATHSIG`, plus EOF on its stdin (tested with SIGKILL). An
  orphan writer could otherwise finish a save that the restarted run is redoing.
- **Death is detected, not waited out**: the trainer polls every step. If the writer exits
  mid-save, the trainer logs it, writes `rank{r}.failed` into the in-flight directory so rank 0
  stops waiting, and starts a new writer at the next save.

### 4.3 Commit protocol (a deviation from SPEC §3.2)

The spec has each rank post a done-ack to a TCPStore key and rank 0 commit. Here the acks are
files and the commit runs in rank 0's writer process:

```
every rank's writer, into <root>/.inflight-<run>-<seq>-step_X/ (a name loaders never read):
  rank{r}.bin.tmp -> fsync -> rename rank{r}.bin -> fsync dir
  rank{r}.json      (its chunk table with checksums, and its RNG), written atomically
rank 0's writer:
  wait for all rank{r}.json   (or any rank{r}.failed, or ckpt.commit_timeout_s -> abandon)
  manifest.json into the in-flight dir (atomic)
  if step_X exists: committed -> move aside to .replaced-step_X; incomplete -> delete
  rename .inflight-... -> step_X; fsync root       <- the commit point
  LATEST; retention (also removes abandoned in-flight dirs and .replaced-*)
```

Why files and not the store: the trainer would have to wait on the store from a background
thread or from the training loop. Collectives from a background thread interleave with FSDP's
and can hang. The writer process can't use the store without importing torch. Rank files are
already on the shared filesystem, so a record next to them costs one small write.

Why a directory rename and not the sync path's "manifest appears in `step_X`": with an in-flight
name, no rank ever writes into a directory that a loader can see. That removes the sync path's
directory-preparation barrier, and with it the last per-save collective. The one cost: between
moving an old committed `step_X` aside and the rename, a crash loses that old step (the loader
then lands on the one before it). This happens only when re-saving a step number that already
exists, and the crash test checks it.

The run id that names in-flight directories is agreed once, at construction (one broadcast).

### 4.4 Plan caching and dedup

- **Plan caching** is implemented, but on CPU it buys almost nothing: the first plan takes
  4.9–5.3 ms, a cached one 3.9 ms. Most of the cached cost is listing the tensors and checking each
  shard's rectangle, which happens every save. The spec's motivation, a planning collective, never
  arises here: each rank's layout is local, and rank 0 learns the others' from their records.
- **Dedup of replicated tensors**: written once, by worst-fit over ranks (largest first, to the
  rank with the fewest bytes, counting its sharded bytes). The assignment is a pure function of
  keys, shapes, dtypes and W, so every rank computes the same one without a collective. With pure
  FSDP the only replicated state is AdamW's scalar `step` per parameter (4 B, but 4 KiB once
  aligned). On `tiny` at W = 2, rank 0 wrote 307 KB more than rank 1 under "rank 0 writes them";
  under worst-fit the gap is 4.6 KB. That is real but tiny; it would matter for HSDP replicas.

### 4.5 Measured (laptop CPU, NVMe; not a published claim)

`tiny` (10.0M params), W = 2, i7-13620H laptop (16 threads), torch 2.16.0+cpu, checkpoint on the
NVMe root disk, 8 saves one training step apart (a step is ~1.7 s here, so the previous save is
always done). `make bench-ckpt` (`bench/ckpt_async.py`); ranges are two runs, raw output of the
second in `results/cpu-laptop/ckpt_async.json`.

| per rank, ~60 MB each | sync | async |
|---|---|---|
| blocking (stall δ), steady median | 352–362 ms | **14.4–14.9 ms** |
| blocking, first save | 367–373 ms | 70–105 ms (starts the writer, faults in the buffer) |
| of which snapshot copy | 16 ms | 10.6 ms |
| persist (write + fsync + rename) | 310–312 ms | 324–327 ms (in the writer) |
| snapshot → committed (time-to-durable) | = blocking | 346–353 ms |

So δ drops by about 24× and time-to-durable is about the same as a sync save. The CPU number says
little about GPUs, where the snapshot is a device-to-host copy over PCIe; week 7 measures that.

### 4.6 Tests and what they discriminate

- **Crash consistency, SPEC §4.4** (`tests/test_crash_consistency.py`): 200 seeded cases, each
  killing the writer during a save. In 96 the kill is at a random byte of the rank file; the
  rest are spread over every named point from `after_rank_tmp` to `after_latest`. 55 of the 200
  re-save an already committed step. Oracle: the save is committed iff the writer passed the
  rename. The loader returns exactly the newest committed tensors, every `step_*` directory has a
  valid manifest, and the same checkpointer's next save commits and cleans up. Writing the
  manifest after the rename instead of before (an injected bug) fails 29 of the 200.
- **Multi-rank writer death** (`tests/test_ckpt_async_dist.py`, W = 2): rank 1's writer killed
  before its record, or rank 0's before the manifest is renamed. Every rank finishes (nobody
  hangs), nothing commits, the previous checkpoint loads exactly, and the next save commits.
- **Snapshot semantics**: with the writer held back, training mutates params, optimizer state,
  scheduler, RNG and the caller's loader dict before a byte is written. The checkpoint holds the
  values from the moment of `save()`. Bitwise resume runs in three variants: sync, async, and
  async with the writer delayed 2 s, so training runs two steps past the save before it is
  written. Deferring the staging copy until later (an injected bug) fails the unit test and
  2 of the 3 bitwise variants.
- **Skip backpressure at W = 2**: rank 0's writer is held back and rank 1's is idle when the next
  save is due. Both ranks skip it (a rank-local decision would let rank 1 write a save that can
  never commit), and the save after that commits.
- **Empty and uneven shards, async**: the W = 3 zero-row round trip runs with both checkpointers.
  Bitwise resume runs at W = 2 and 3 for sync, W = 3 for async, and W = 2 for delayed async.
- Writer lifecycle: same writer and one plan across steady-state saves; the writer dies with a
  SIGKILLed trainer; the writer never imports torch; block and skip backpressure behave as
  described; nothing is left in `/dev/shm`.

### 4.7 Not verified yet, and known limits

- **The GPU path has not run.** That means the side-stream copy, the CUDA event,
  `cudaHostRegister` on the shared buffer, and "launch only" vs "copy complete" timing. No GPU
  test suite runs on the laptop, so it waits for the week-7 node. The week-5 milestone's nsys
  overlap trace is therefore still open. First check on the node: `cudaHostRegister` returns 0
  and `staging.tensor.is_pinned()` is true. Otherwise every `non_blocking` copy quietly becomes a
  synchronous one. The snapshot has its own NVTX range, `ckpt/snapshot`, inside `ckpt/save`.
- **Ablation switches**: only `ckpt.mode` (sync/async) and `ckpt.dedup` can be toggled. SPEC
  §5's turn-on-one-at-a-time study also needs pinning, the side stream and the plan cache to be
  switchable. Week 7.
- **Metrics gaps** (for week 6's goodput accounting): a save that commits inside `close()` is
  never logged with its `ckpt_durable_ms`, and abandoned or dead-writer saves go only to stderr.
- Host RAM: each rank stages its whole shard, so a node needs host RAM equal to the checkpoint
  size. There is no chunked staging fallback yet (SPEC §5 E7).
- One save in flight: if persisting takes longer than the save interval, block mode turns the
  difference into stall, and skip mode drops saves. Both are logged.
- The crash tests simulate process death. Power loss (data in the page cache but not on disk)
  is not simulated, though every file and directory is fsynced before the commit point.
