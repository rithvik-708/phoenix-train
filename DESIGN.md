# phoenix-train design

Sections fill in as each week lands. Week 2: the data path.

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

`batch_hash = xxh64(sorted global sample ids)` is logged every step. Week 4's elastic test
compares these sequences across a W change.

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
