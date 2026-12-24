# FSDP2 dim-0 sharding on CPU + gloo (observed, not assumed)

Source: `scripts/spike_fsdp2_cpu.py`, torch 2.16.0+cpu, Python 3.12.16, gloo, 2026-12-24 run on the laptop.

- `fully_shard` per submodule + root works on a CPU `init_device_mesh("cpu", (W,))` with gloo,
  for W = 2, 3, 4, with both the default policy (fp32) and
  `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`.
- Every parameter is a DTensor with placement `Shard(dim=0)`. AdamW `exp_avg` has the same local
  shape as its parameter, so optimizer state follows the param layout exactly.
- Local shapes follow `torch.chunk` semantics: chunk = ceil(dim0 / W); rank r holds rows
  `[min(r·chunk, dim0), min((r+1)·chunk, dim0))`. Trailing ranks can hold **zero rows**.

| global dim0 | W | local rows per rank |
|---|---|---|
| 2  | 2 | 1, 1 |
| 2  | 3 | 1, 1, **0** |
| 2  | 4 | 1, 1, **0, 0** |
| 10 | 2 | 5, 5 |
| 10 | 3 | 4, 4, **2** |
| 10 | 4 | 3, 3, 3, **1** |

Consequences for week 4 (resharding):
- The saved-chunk rectangle for rank r is `offset = min(r·ceil(n/W), n)`, `rows = max(0, min(n, (r+1)·ceil(n/W)) - offset)`.
- Empty chunks (rows = 0) must be legal in the manifest and the reader. Don't skip ranks just because they hold nothing.
- Offsets verified, not only row counts: `tests/test_fsdp_cpu.py` asserts `to_local()` equals
  `full_tensor()[off:off+rows]` for every parameter at W = 1..4.
- `to_local()` returns the unpadded local tensor; padding is internal to FSDP2 and doesn't appear in what we save.
