# Postmortem log

Real problems hit during development, newest first.

## 2026-12-25: retention could delete the checkpoint it had just committed

**Found by** review, before it ran in anger. `_retain` ranked committed checkpoints by step number
and assumed the highest was the one just written. A run that resumed from an older step, or
started with `--resume none` in a used root, would save step 10 into a root holding steps 100,
200 and 300. With keep = 3 it kept 300/200/100 and **deleted step 10**, then pointed `LATEST` at
the deleted directory. The next auto-resume would have jumped to step 300 from the abandoned run.

**Fix.** Retention is relative to the step just committed: never delete it, keep K−1 committed
checkpoints older than it, remove newer step dirs as an abandoned timeline (logged). Re-saving a
committed step now moves the old one aside and deletes it only after the new manifest commits,
which is what SPEC §3.2 asks for. Same pass: any exception while reading a checkpoint is now a
fallback reason (previously only `CheckpointError`), so one rank's `KeyError` can't leave the
others blocked in the all-reduce. All three tests fail on the earlier commit.

## 2026-12-25: the first kill-and-resume demo didn't kill anything

**Symptom.** The first end-to-end CLI demo (SIGKILL a 2-rank run at step 25, resume) reported
30/30 steps bitwise equal, but `metrics.jsonl` had 40 lines, not the expected 25 + 10.

**Cause.** The run was launched as `setsid uv run torchrun ... &`, and the kill was
`kill -9 -- -$!`. It printed `No such process`, which I missed. The kill reached nothing, the
"killed" run finished to step 30, and meanwhile the "resumed" run wrote into the same checkpoint
root. The result looked like success and proved nothing. **Why** the process group didn't exist is
not established: a later reproduction of `setsid uv run python ... &` in the same shell gave
`$!` = the process-group id, and the group kill worked.

**Fix.** Kill by command line (`pkill -9 -f -- "--out <run dir>"`), then check that no process
matches before resuming, and fail if one does. That's now `scripts/resume_demo.sh` (`make resume-demo`).
The rerun killed at step 25 (25 lines), resumed from step 20, and all 30 steps matched.

**Lesson.** Check the demo itself: count the side effects you expect (log lines, directories) and
not only the final comparison. It also exposed a real gap: nothing stops two jobs writing one
checkpoint root. Recorded in DESIGN.md §2.6; week 6 adds a lock.

## 2026-12-25: prefetch evicted the block it was about to need (hidden by a flattering metric)

**Symptom.** None at first: the cache's hit rate was ~0.998 everywhere. That hit rate counted every
`get()`, so the dozens of reads of a resident shard within a block swamped everything else, and
the convergence test's `hit_rate > 0.5` assertion couldn't fail. After switching to per-shard-load
accounting (hit = prefetched before first use, miss = fetched synchronously on the training path),
the same test failed: hit rate 0.33 on rank 0. E6 at the minimum cache size: 38 sync misses over
3 epochs, hit rate 0.80.

**Investigation.** Traced cache residency per step (2 shards per block, limit = 4 shards):
- step 24: resident [11, 4, 3, 12]; the current block is 0 = {3, 12}; next is block 1 = {11, 4}.
- step 25: the batch straddles blocks 0→1. After reading, prefetch's window is block 1 + block 2
  = [11, 4, 7, 0]. Protection is still the batch-time set {3, 11, 12}. To make room for shard 7
  (block 2), the LRU picked shard 4, which is in block 1, the block about to be read.
- step 26: shard 4 is a synchronous miss.

**Cause.** `prefetch()` protected only the current batch's shards, not the earlier entries of its
own priority-ordered window. So fetching a later block could evict an earlier one.

**Fix.** Fetching a shard now protects every shard that precedes it in the window. Regression test:
after the first batch, three epochs at the floor limit with dozens of block changes produce zero
synchronous misses. It fails for 2 of 3 seeds without the fix. E6 at the floor: 38 → 4 misses
(the cold first block), hit rate 0.80 → 0.98.

**Lesson.** A metric that can't fail isn't telling you anything. The per-read hit rate wasn't
wrong, just uninformative, and it hid a real scheduling bug.

## 2026-12-25: FineWeb-Edu prep "failed" after it had succeeded

**Symptom.** `make data-smoke` exited with code 134 (SIGABRT), and a second run with code 139,
after printing its summary. The dataset directory, manifest included, was complete.

**Cause (bisected, not fully root-caused).** `Fatal Python error: PyGILState_Release ...` during
interpreter finalization. The faulthandler dump shows only the main thread, in native code with
no Python frame, so the dump doesn't name the culprit. Bisection on the same machine:
- streaming 3,000 rows with `datasets` and exiting: aborts (exit 134);
- the same with `import torch` first: hangs at exit (killed by a 300 s timeout);
- tiktoken `encode_ordinary_batch` with 8 threads and exiting: clean.

So the HF `datasets` streaming stack misbehaves at teardown. Which of its native threads
(pyarrow, fsspec, huggingface_hub) is responsible wasn't pinned down. Our own code had already
finished: the manifest was fsynced and renamed.

**Fix.** After a successful fineweb prep: flush stdout/stderr and `os._exit(0)`. This is safe
only because the manifest-last protocol makes "manifest exists" equal to "dataset complete".
A crash at *any* point leaves either no manifest or a complete dataset. Two independent 2M-token
runs then produced the same `dataset_id`.

## 2026-12-25: cache-limit test crashed while listing the cache directory

**Symptom.** `test_cache_never_exceeds_limit` failed with `FileNotFoundError` on a
`shard_00008.bin.part` file.

**Cause.** The helper that sums on-disk bytes listed the directory and then `stat`ed each file.
Meanwhile the prefetch thread renamed the `.part` file to its final name. The cache itself was
correct; the measurement raced it.

**Fix.** Skip files that vanish between listing and `stat`. The in-flight `.part` bytes are
already counted in the reservation, so "on disk ≤ limit" still holds. Ran 3× clean.

## 2026-12-24: W=3 run "diverges" from W=1 in one embedding element

**Symptom.** `test_same_optimization_at_any_world_size` failed on `tok_emb.weight` at W=3. Losses
matched W=1 to 1e-5 over 3 steps, and W=2 passed.

**Investigation.** Exactly 1 of 262,144 elements differed: `tok_emb[1898, 89]`, by 1.75e-4. Every
other parameter was within ~1e-6. Measured (scripts not kept, numbers recorded here):
- Not a shard-boundary effect: at W=3 rank 2 holds rows 1366–2047, so row 1898 is mid-shard.
- Token 1898 appears 3 times in step 1's inputs and never in steps 0 or 2. The reduced step-1
  gradient of row 1898 matches between W=1 and W=3 to 8.2e-9 (row max |g| = 3.8e-3).
- Element 89 of that row is an exact cancellation of three contributions: g = −1.57e-9 at W=1
  and exactly 0.0 at W=3 (127 vs 128 nonzeros in the row).
- Rerunning the same W=1 vs W=3 comparison with SGD instead of AdamW: worst |Δparam| = 6.0e-8.

**Cause.** AdamW's bias-corrected update is `lr · g / (|g| + ε)` on the first step a gradient
appears. With g = 1.57e-9 and ε = 1e-8 that is ≈ 0.14·lr; with g = 0 it is 0. Over the warmup LRs
that adds up to the observed 1.75e-4. Changing W changes the floating-point reduction order, and
Adam turns that noise into a visible update wherever a gradient cancels to ~0, so this can't be
made bitwise across world sizes.

**Fix.** The test now asserts: ≥ 99.99% of elements within fp32 noise, and no element further off
than `steps · lr`. This is also why the elastic (W→W′) resume test in week 4 compares batch hashes
exactly but losses only within a tolerance.

## 2026-12-24: tiny model didn't learn the first synthetic dataset

**Symptom.** A 50-step, 2-rank run on `tiny` went 9.07 → 9.29: loss rose slightly above ln(8192).

**Cause.** The data was "a random motif repeated to fill the sequence". Uniform random tokens give
no unigram or bigram signal; the only way to lower the loss is in-context copying, which this
model evidently didn't learn within 50 steps (not investigated further). A convergence check needs
data whose structure a tiny model can pick up quickly.

**Fix.** Sparse seeded Markov chain over 512 active tokens, 4 successors each (entropy floor ln 4 ≈ 1.39).
Same run: 9.07 → 1.78 in 50 steps.

## 2026-12-25: gloo rank aborts at interpreter exit on CI

**Symptom.** Both CI runs for PR #3 failed, each on a different W=3 test
(`test_bitwise_resume_same_world_size[3]`, `test_elastic_resume_reads_identical_batches[2-3]`):
`process N terminated with signal SIGABRT`, stderr `terminate called without an active exception`,
after training had finished. Locally the tests passed 24/24.

**Evidence.**
- Pinning the tests to 2 cores (`taskset -c 0,1`) reproduces it: 3/8 runs of the two tests failed.
- `main` (week 3, no resharding code) fails the same way under the same pinning (2/8), so the
  race predates week 4. Week 3's CI passed by luck.
- `PYTHONFAULTHANDLER` shows `<no Python frame>`: the abort happens during interpreter
  finalization, after `destroy_process_group()` has returned.
- A native backtrace (each rank under its own gdb, 21 attempts to catch one) shows the aborting
  thread is gloo's worker `pt_gloo_runloop`:
  `ProcessGroupGloo::runLoop` → `~AsyncAllgatherCoalescedWork` → `TensorImpl::decref_pyobject` →
  `gil_scoped_acquire` → `take_gil` → `PyThread_exit_thread` → forced unwind → `std::terminate`.

**Cause.** The worker marks an FSDP all-gather complete, which releases the main thread, and only
then drops its own reference to the work. On a starved CPU the main thread can reach finalization
in that gap. The work's output tensors are owned by Python, so dropping the last reference needs
the GIL. During finalization CPython makes any non-main thread that asks for the GIL exit, and that
unwinds a noexcept destructor, so the process aborts. `destroy_process_group()` doesn't prevent it:
gloo's `shutdown()` doesn't join its workers, and FSDP/DTensor objects still hold the group.

**What didn't work.** `dist.barrier()` before destroy: 0/30 aborts in one resume phase versus 4/30
without, but 2 of the next 3 full-suite runs on 2 cores still aborted. It only shrank the window.

**Fix (a workaround for torch behaviour).** `phoenix.train.trainer.exit_process()` flushes stdio
and calls `os._exit`, skipping finalization. The test spawner (`tests/_dist.py`) calls it after
each rank's function returns, and so does the trainer CLI after `main()`. A rank that raises
still exits through the normal path and can still hit this abort, but then it is failing anyway.
