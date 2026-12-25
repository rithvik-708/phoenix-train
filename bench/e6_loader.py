"""E6 (data loader): throughput alone, resume seek time vs. position, cache hit rate vs. limit.

  uv run python bench/e6_loader.py --data data/synthetic-tiny [--out results/<run>/e6.json]

Numbers are for the machine they ran on; nothing here is a published claim until it is pinned
in results/ with hardware and disk info.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

from phoenix.data.loader import TokenLoader
from phoenix.data.prep import prep_synthetic
from phoenix.data.shards import DatasetManifest


def cpu_model() -> str:
    """The CPU, for results files (not the hostname, which can identify a person)."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def bench(args: argparse.Namespace) -> dict:
    kw = dict(seq_len=args.seq_len, global_batch=args.global_batch, seed=0, block_shards=4)
    res: dict = {"cpu": cpu_model(), "python": platform.python_version(), **kw}

    ld = TokenLoader(args.data, **kw)
    n = ld.num_samples
    ld.next_batch()  # warm the page cache for a fair "loader alone" number
    t0 = time.perf_counter()
    steps = args.steps
    for _ in range(steps):
        ld.next_batch()
    dt = time.perf_counter() - t0
    res["samples_per_s"] = steps * args.global_batch / dt
    res["tokens_per_s"] = res["samples_per_s"] * args.seq_len

    seeks = {}
    for frac in (0.0, 0.25, 0.5, 0.75, 0.999, 5.5):  # 5.5 = halfway through epoch 5
        state = {**ld.state_dict(), "epoch": int(frac), "samples_consumed": int((frac % 1) * n)}
        fresh = TokenLoader(args.data, **kw)
        t0 = time.perf_counter()
        fresh.load_state_dict(state)
        fresh.next_batch()
        seeks[str(frac)] = (time.perf_counter() - t0) * 1e3
    res["seek_plus_first_batch_ms"] = seeks

    # Cache sweep on a dataset with many shards (the tiny one fits in the minimum cache).
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        prep_synthetic(src, tokens=64 * 65_536, vocab_size=8192, seed=1, shard_tokens=65_536)
        m = DatasetManifest.load(src)
        shard = max(s.nbytes for s in m.shards)
        floor = 2 * kw["block_shards"] * shard
        hit = {}
        for mult in (1.0, 1.5, 2.0, 4.0, 8.0):
            lim = int(mult * floor)
            c = TokenLoader(src, cache_dir=Path(td) / f"c{mult}", cache_limit_bytes=lim, **kw)
            for _ in range(3 * c.num_samples // args.global_batch):
                c.next_batch()
            c.close()
            assert c.cache is not None
            s = c.cache.stats
            hit[f"{mult}x_floor"] = {
                "limit_shards": lim // shard,
                "hit_rate": round(s.hit_rate, 4),
                "misses": s.misses,
                "waits": s.waits,
                "evictions": s.evictions,
                "peak_bytes": s.peak_bytes,
                "limit_bytes": lim,
            }
    res["cache_3_epochs_64_shards"] = hit
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--global-batch", type=int, default=24)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = bench(args)
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
