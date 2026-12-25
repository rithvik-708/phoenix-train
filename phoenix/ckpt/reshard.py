"""Load-time resharding: which saved bytes fill which rows of this rank's target (week 4).

A saved tensor is a set of chunks that tile dim 0 of the global tensor: chunk c holds rows
[c.global_offsets[0], c.global_offsets[0] + c.local_shape[0]) in row-major order, so rows are
contiguous byte ranges. A target (this rank's shard at the new world size) is also a row range.
Planning is interval intersection on dim 0: pure arithmetic, no torch.distributed, so it is
property-tested on one process.

FSDP2 shards dim 0 with torch.chunk semantics, so at world size W rank r holds rows
[min(r*ceil(n/W), n), min((r+1)*ceil(n/W), n)): trailing ranks may hold zero rows, and a target
row range can straddle any number of saved chunks (4 -> 3, 1 -> 4, ...).

Integrity: a chunk's checksum covers the whole chunk, so a chunk that overlaps the target is read
whole and verified before its rows are used. A rank reads every chunk it overlaps, not only the
overlapping rows: 1x in total when W' divides W, up to W'x when loading a W=1 checkpoint
(DESIGN.md §3.3). LoadResult reports bytes read and bytes needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from phoenix.ckpt.format import CheckpointError, dtype_from_name


def chunk_rows(n: int, world: int, rank: int) -> tuple[int, int]:
    """(start, rows) of `rank`'s dim-0 shard of n rows at world size `world` (torch.chunk)."""
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"bad rank {rank} for world {world}")
    chunk = math.ceil(n / world) if n else 0
    start = min(rank * chunk, n)
    return start, min(start + chunk, n) - start


@dataclass(frozen=True)
class ReadOp:
    chunk: int  # index into the tensor's (sorted) chunk list
    src_row: int  # first row within the saved chunk
    dst_row: int  # first row within the target
    rows: int


def row_bytes(t: dict[str, Any]) -> int:
    itemsize = dtype_from_name(t["dtype"]).itemsize
    return math.prod(t["global_shape"][1:]) * itemsize


def sorted_chunks(key: str, t: dict[str, Any]) -> list[dict[str, Any]]:
    """The tensor's chunks ordered by first row, checked to tile dim 0 exactly once."""
    gshape = t["global_shape"]
    if not gshape:
        if len(t["chunks"]) != 1:
            raise CheckpointError(f"{key}: 0-dim tensor with {len(t['chunks'])} chunks")
        return list(t["chunks"])
    chunks = sorted(t["chunks"], key=lambda c: c["global_offsets"][0])
    rb = row_bytes(t)
    expect = 0
    for c in chunks:
        off, shape = c["global_offsets"], c["local_shape"]
        if len(shape) != len(gshape) or shape[1:] != gshape[1:] or any(off[1:]):
            raise CheckpointError(f"{key}: chunk {off}+{shape} is not a dim-0 slab of {gshape}")
        if off[0] != expect:
            raise CheckpointError(f"{key}: chunks leave a gap/overlap at row {expect}")
        if c["nbytes"] != shape[0] * rb:
            raise CheckpointError(f"{key}: chunk at row {off[0]} has {c['nbytes']} bytes")
        expect += shape[0]
    if expect != gshape[0]:
        raise CheckpointError(f"{key}: chunks cover {expect} of {gshape[0]} rows")
    return chunks


def plan(chunks: list[dict[str, Any]], start: int, rows: int) -> list[ReadOp]:
    """Read ops that fill target rows [start, start+rows) from sorted, tiling chunks."""
    ops = []
    stop = start + rows
    for i, c in enumerate(chunks):
        c0 = c["global_offsets"][0]
        c1 = c0 + c["local_shape"][0]
        lo, hi = max(start, c0), min(stop, c1)
        if lo < hi:
            ops.append(ReadOp(chunk=i, src_row=lo - c0, dst_row=lo - start, rows=hi - lo))
    if sum(op.rows for op in ops) != rows:
        raise CheckpointError(f"rows [{start}, {stop}) not covered by the saved chunks")
    return ops
