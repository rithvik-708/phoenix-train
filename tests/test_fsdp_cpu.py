"""FSDP2 on CPU + gloo: same optimization at any world size, shards follow torch.chunk."""

import json
import math

import pytest
import torch
from _dist import run_distributed, small_config

from phoenix.train.trainer import Trainer, init_distributed, shutdown_distributed

pytestmark = pytest.mark.distributed
STEPS = 3


def _train_worker(rank, world, out_dir, data_path):
    cfg = small_config(data_path)
    info = init_distributed(timeout_s=120)
    tr = Trainer(cfg, info, metrics_path=f"{out_dir}/metrics.jsonl")
    losses = tr.fit(STEPS)
    shards = {}
    for name, p in tr.model.named_parameters():
        shards[name] = [list(p.shape), list(p.to_local().shape)]
        exp_avg = tr.opt.state[p]["exp_avg"].to_local()
        assert exp_avg.shape == p.to_local().shape, name
    full = {n: p.full_tensor() for n, p in tr.model.named_parameters()}
    # Offsets, not just row counts: rank r holds rows [r*ceil(n/W), ...) of the full tensor.
    for name, p in tr.model.named_parameters():
        n = p.shape[0]
        chunk = math.ceil(n / world)
        off = min(n, rank * chunk)
        rows = p.to_local().shape[0]
        assert torch.equal(p.to_local(), full[name][off : off + rows]), (name, rank)
    with open(f"{out_dir}/shards_rank{rank}.json", "w") as f:
        json.dump(shards, f)
    if rank == 0:
        torch.save({"losses": losses, "params": full}, f"{out_dir}/result.pt")
    tr.close()
    shutdown_distributed()


@pytest.fixture(scope="module")
def runs(tmp_path_factory, small_dataset):
    out = {}
    for w in (1, 2, 3, 4):
        d = tmp_path_factory.mktemp(f"w{w}")
        run_distributed(_train_worker, w, str(d), str(small_dataset))
        out[w] = d
    return out


def test_same_optimization_at_any_world_size(runs):
    ref = torch.load(runs[1] / "result.pt")
    for w in (2, 3, 4):
        got = torch.load(runs[w] / "result.pt")
        # Reduction order changes with W, so not bitwise; fp32 agreement is tight.
        torch.testing.assert_close(got["losses"], ref["losses"], rtol=1e-5, atol=1e-5)
        # Params: Adam's m/sqrt(v) turns reduction-order noise on a near-zero gradient into a
        # full-size (~lr) update, so a handful of elements may differ by up to one Adam step.
        # Assert: >= 99.99% of elements within fp32 noise, and no element beyond one step.
        lr = small_config("unused").train.lr
        for name, p in ref["params"].items():
            diff = (got["params"][name] - p).abs()
            tight = diff <= 1e-5 + 1e-4 * p.abs()
            frac_bad = 1.0 - tight.float().mean().item()
            assert frac_bad < 1e-4, (w, name, frac_bad)
            assert diff.max().item() < STEPS * lr, (w, name, diff.max().item())


@pytest.mark.parametrize("w", [3, 4])
def test_shards_follow_torch_chunk_on_dim0(runs, w):
    seen_uneven = False
    for rank in range(w):
        shards = json.loads((runs[w] / f"shards_rank{rank}.json").read_text())
        for name, (glob, local) in shards.items():
            n = glob[0]
            chunk = math.ceil(n / w)
            expect_rows = max(0, min(n, (rank + 1) * chunk) - min(n, rank * chunk))
            assert local[0] == expect_rows, (name, rank, glob, local)
            assert local[1:] == glob[1:], name
            seen_uneven |= n % w != 0
    assert seen_uneven, f"test model should contain at least one dim0 not divisible by {w}"


def test_metrics_jsonl_has_every_field(runs):
    from phoenix.train.metrics import JsonlLogger

    lines = (runs[2] / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == STEPS
    hashes = []
    for i, line in enumerate(lines, 1):
        rec = json.loads(line)
        assert set(JsonlLogger.FIELDS) <= set(rec)
        assert rec["step"] == i
        hashes.append(rec["batch_hash"])
    other = [
        json.loads(x)["batch_hash"] for x in (runs[3] / "metrics.jsonl").read_text().splitlines()
    ]
    assert hashes == other  # W=2 and W=3 read the same samples every step


def _init_worker(rank, world, out_dir, data_path):
    from phoenix.train.model import Transformer
    from phoenix.train.trainer import build_model

    cfg = small_config(data_path)
    info = init_distributed(timeout_s=120)
    model = build_model(cfg, info)
    ref = Transformer(cfg.model)
    ref.init_weights(cfg.train.seed)
    ref_params = dict(ref.named_parameters())
    for name, p in model.named_parameters():
        assert torch.equal(p.full_tensor(), ref_params[name].detach()), (name, world)
    assert torch.equal(model.rope_cos, ref.rope_cos) and torch.equal(model.rope_sin, ref.rope_sin)
    shutdown_distributed()


@pytest.mark.parametrize("world", [1, 2, 3])
def test_sharded_init_is_bitwise_the_full_init(tmp_path, small_dataset, world):
    # build_model materializes only local shards (meta-device build); values must not change.
    run_distributed(_init_worker, world, str(tmp_path), str(small_dataset))
