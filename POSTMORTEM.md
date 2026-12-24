# Postmortem log

Real problems hit during development, newest first.

## 2026-12-24: W=3 run "diverges" from W=1 in one embedding element

**Symptom.** `test_same_optimization_at_any_world_size` failed on `tok_emb.weight` at W=3. Losses
matched W=1 to 1e-5 over 3 steps, and W=2 passed.

**Investigation.** Exactly 1 of 262,144 elements differed, by 1.75e-4. Every other parameter was within ~1e-6.

**Cause.** Not a sharding bug. AdamW's update is `lr · m / (√v + ε)`. For an element whose true
gradient is ~0, the gradient is pure reduction-order noise (~1e-9) that differs between W=1 and W=3,
and `m/√v` normalizes that noise to a full-size step of ~lr in an arbitrary direction. Changing W
changes the order of floating-point reductions, so this can't be made bitwise.

**Fix.** The test now asserts what is actually true: ≥ 99.99% of elements within fp32 noise, and no
element further off than `steps · lr`. This is also why the elastic (W→W′) resume test in week 4
compares batch hashes exactly but losses only within a tolerance.

## 2026-12-24: tiny model didn't learn the first synthetic dataset

**Symptom.** A 50-step, 2-rank run on `tiny` went 9.07 → 9.29: loss rose slightly above ln(8192).

**Cause.** The data was "a random motif repeated to fill the sequence". Uniform random tokens give
no unigram or bigram signal, and copying needs induction heads, which don't form in 50 steps.
The first test of "does it converge" was testing the wrong thing.

**Fix.** Sparse seeded Markov chain over 512 active tokens, 4 successors each (entropy floor ln 4 ≈ 1.39).
Same run: 9.07 → 1.78 in 50 steps.
