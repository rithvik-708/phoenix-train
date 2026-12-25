"""SPEC §4.3: elastic resume. Save at W, kill, resume at W' != W.

The data order does not depend on W, so every step after the resume reads exactly the same
samples: batch_hash must match the uninterrupted run 100%. Losses cannot be bitwise equal: the
reduction order of the gradient reduce-scatter changes with W (docs/notes, POSTMORTEM week 1),
so they are compared with a tolerance measured on this config.
"""

import json
import os

import pytest
import torch.distributed as dist
from _dist import run_distributed, small_config

from phoenix.train.trainer import Trainer, init_distributed, shutdown_distributed

pytestmark = pytest.mark.distributed
N, K, KILL = 10, 4, 6
LOSS_ATOL = 2e-5  # measured max |Δloss| over these steps: see DESIGN.md §3


def _cfg(data_path):
    return small_config(data_path, ckpt={"every": K, "keep": 2})


def _straight(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info, metrics_path=f"{out_dir}/straight.jsonl")
    tr.fit(N)
    tr.close()
    shutdown_distributed()


def _killed(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(_cfg(data_path), info, ckpt_dir=f"{out_dir}/ckpt")
    tr.fit(KILL)
    tr.wait_checkpoint()
    dist.barrier()
    os._exit(0)


def _resumed(rank, world, out_dir, data_path):
    info = init_distributed(timeout_s=120)
    tr = Trainer(
        _cfg(data_path), info, metrics_path=f"{out_dir}/resumed.jsonl", ckpt_dir=f"{out_dir}/ckpt"
    )
    res = tr.resume()
    assert res is not None and res.step == K and res.saved_world_size != world
    tr.fit(N)
    tr.close()
    shutdown_distributed()


def _records(path):
    return {r["step"]: r for r in map(json.loads, open(path))}


@pytest.mark.parametrize("w_from,w_to", [(4, 2), (2, 3)])
def test_elastic_resume_reads_identical_batches(tmp_path, small_dataset, w_from, w_to):
    run_distributed(_straight, w_from, str(tmp_path), str(small_dataset))
    run_distributed(_killed, w_from, str(tmp_path), str(small_dataset))
    run_distributed(_resumed, w_to, str(tmp_path), str(small_dataset))
    ref, got = _records(tmp_path / "straight.jsonl"), _records(tmp_path / "resumed.jsonl")
    assert sorted(got) == list(range(K + 1, N + 1))
    assert all(got[s]["batch_hash"] == ref[s]["batch_hash"] for s in got)  # 100% match
    diffs = {s: abs(got[s]["loss"] - ref[s]["loss"]) for s in got}
    print(f"\n{w_from}->{w_to} max |dloss| = {max(diffs.values()):.3e}", diffs)
    assert max(diffs.values()) < LOSS_ATOL, diffs
