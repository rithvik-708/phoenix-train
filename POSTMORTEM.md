# Postmortem log

Real problems hit during development, newest first.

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
