"""Resharding planner (single process): row-range intersection over saved chunks."""

import random

import pytest

from phoenix.ckpt import reshard
from phoenix.ckpt.format import CheckpointError

ROW_BYTES = 12  # [n, 3] float32


def _saved(n, w):
    chunks = []
    for r in range(w):
        start, rows = reshard.chunk_rows(n, w, r)
        chunks.append(
            {
                "rank": r,
                "global_offsets": [start, 0],
                "local_shape": [rows, 3],
                "nbytes": rows * ROW_BYTES,
            }
        )
    random.Random(n * 31 + w).shuffle(chunks)  # manifest order must not matter
    return {"global_shape": [n, 3], "dtype": "float32", "chunks": chunks}


def test_chunk_rows_matches_torch_chunk():
    import torch

    for n in range(0, 30):
        for w in range(1, 6):
            pieces = torch.arange(n).chunk(w) if n else ()
            for r in range(w):
                start, rows = reshard.chunk_rows(n, w, r)
                got = list(range(start, start + rows))
                want = pieces[r].tolist() if r < len(pieces) else []
                assert got == want, (n, w, r)


@pytest.mark.parametrize("seed", range(200))
def test_plan_partitions_every_target_exactly(seed):
    rng = random.Random(seed)
    n = rng.choice([1, 2, 3, 5, 7, 10, 64, 350, rng.randint(1, 1000)])
    w, w2 = rng.randint(1, 8), rng.randint(1, 8)
    t = _saved(n, w)
    chunks = reshard.sorted_chunks("k", t)
    covered = []
    for r in range(w2):
        start, rows = reshard.chunk_rows(n, w2, r)
        ops = reshard.plan(chunks, start, rows)
        filled = []
        for op in ops:
            c = chunks[op.chunk]
            c0 = c["global_offsets"][0]
            assert op.src_row >= 0 and op.src_row + op.rows <= c["local_shape"][0]
            filled += [(op.dst_row + i, c0 + op.src_row + i) for i in range(op.rows)]
        # dst row d of the target must hold global row start + d, each exactly once
        assert sorted(filled) == [(d, start + d) for d in range(rows)], (n, w, w2, r)
        covered += [g for _, g in filled]
    assert sorted(covered) == list(range(n))


def test_zero_row_targets_and_chunks():
    t = _saved(2, 3)  # rows [1, 1, 0]
    chunks = reshard.sorted_chunks("k", t)
    assert reshard.plan(chunks, 2, 0) == []  # rank 2 at W=3 holds nothing
    ops = reshard.plan(chunks, 0, 2)  # W=1 target reads both non-empty chunks
    assert [(op.src_row, op.dst_row, op.rows) for op in ops] == [(0, 0, 1), (0, 1, 1)]


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda cs: cs.pop(), "cover|gap"),
        (lambda cs: cs[1]["global_offsets"].__setitem__(0, cs[1]["global_offsets"][0] + 1), "gap"),
        (lambda cs: cs[0].__setitem__("nbytes", 5), "bytes"),
        (lambda cs: cs[0]["local_shape"].__setitem__(1, 4), "slab"),
    ],
)
def test_bad_tilings_are_rejected(mutate, match):
    t = _saved(10, 4)
    t["chunks"].sort(key=lambda c: c["global_offsets"][0])
    mutate(t["chunks"])
    with pytest.raises(CheckpointError, match=match):
        reshard.sorted_chunks("k", t)
