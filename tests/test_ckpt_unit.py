"""Checkpointer on one process: format, round trip, RNG, fallback, crash points, retention."""

import json
import multiprocessing as mp
import os
import random

import numpy as np
import pytest
import torch

from phoenix.ckpt import format as fmt
from phoenix.ckpt.checkpointer import FAULT_POINTS, Checkpointer

LR = 1e-2


def _toy(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 3))
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=LR,
        foreach=True,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    return model, opt, sched


def _step(model, opt, sched, i):
    g = torch.Generator().manual_seed(100 + i)
    x = torch.randn(4, 8, generator=g)
    loss = model(x).square().mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    sched.step()
    return float(loss.detach())


def _trained(steps, seed=0):
    model, opt, sched = _toy(seed)
    for i in range(steps):
        _step(model, opt, sched, i)
    return model, opt, sched


def _params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def test_round_trip_is_exact_and_continues_bitwise(tmp_path):
    model, opt, sched = _trained(4)
    Checkpointer(tmp_path).save(4, model, opt, sched, state={"note": "x"}, config_hash="abc")
    m2, o2, s2 = _toy(seed=99)  # different init: everything must come from the checkpoint
    res = Checkpointer(tmp_path).load(m2, o2, s2, config_hash="abc")
    assert res is not None and res.step == 4 and res.state["note"] == "x"
    for n, p in model.named_parameters():
        assert torch.equal(p, dict(m2.named_parameters())[n]), n
        for k, v in opt.state[p].items():
            assert torch.equal(v, o2.state[dict(m2.named_parameters())[n]][k]), (n, k)
    assert [g["lr"] for g in o2.param_groups] == [g["lr"] for g in opt.param_groups]
    assert s2.state_dict() == sched.state_dict()
    # Same next steps, bit for bit (lr is mid-warmup, so a stale lr would show).
    a = [_step(model, opt, sched, i) for i in range(4, 8)]
    b = [_step(m2, o2, s2, i) for i in range(4, 8)]
    assert a == b
    for n, p in _params(model).items():
        assert torch.equal(p, _params(m2)[n]), n


def test_lr_is_restored_even_though_lambdalr_does_not(tmp_path):
    model, opt, sched = _trained(3)
    Checkpointer(tmp_path).save(3, model, opt, sched)
    m2, o2, s2 = _toy()
    Checkpointer(tmp_path).load(m2, o2, s2)
    assert o2.param_groups[0]["lr"] == pytest.approx(LR * 4 / 10)
    assert o2.param_groups[0]["lr"] != LR / 10  # the value a fresh LambdaLR leaves behind


def test_step0_checkpoint_has_no_optimizer_state(tmp_path):
    model, opt, sched = _toy()
    Checkpointer(tmp_path).save(0, model, opt, sched)
    m2, o2, s2 = _trained(2, seed=5)
    res = Checkpointer(tmp_path).load(m2, o2, s2)
    assert res is not None and res.step == 0
    assert len(o2.state) == 0
    for n, p in model.named_parameters():
        assert torch.equal(p, dict(m2.named_parameters())[n])


def test_rng_state_is_restored(tmp_path):
    model, opt, sched = _toy()
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    Checkpointer(tmp_path).save(1, model, opt, sched)
    before = (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist())
    Checkpointer(tmp_path).load(model, opt, sched)
    after = (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist())
    assert before == after


def test_manifest_layout(tmp_path):
    model, opt, sched = _trained(1)
    stats = Checkpointer(tmp_path).save(1, model, opt, sched, config_hash="h")
    d = tmp_path / "step_00000001"
    m = json.loads((d / "manifest.json").read_text())
    assert m["format"] == fmt.FORMAT and m["version"] == fmt.VERSION and m["world_size"] == 1
    assert (tmp_path / "LATEST").read_text().strip() == d.name
    assert set(os.listdir(d)) == {"rank0.bin", "manifest.json"}
    assert stats.bytes_written == (d / "rank0.bin").stat().st_size
    keys = set(m["tensors"])
    assert "model/0.weight" in keys and "optim/0.weight/exp_avg" in keys
    assert "optim/2.bias/step" in keys
    for t in m["tensors"].values():
        (c,) = t["chunks"]
        assert c["byte_offset"] % fmt.ALIGN == 0
        assert c["local_shape"] == t["global_shape"] and c["global_offsets"] == [0] * len(
            t["global_shape"]
        )
    assert m["state"]["optimizer"]["param_groups"][0]["params"] == ["0.weight", "2.weight"]


def _save_steps(root, steps, keep=10):
    model, opt, sched = _toy()
    ck = Checkpointer(root, keep=keep, log=lambda m: None)
    for s in steps:
        _step(model, opt, sched, s)
        ck.save(s, model, opt, sched)
    return model, opt, sched


def test_corrupt_latest_falls_back_with_reason(tmp_path):
    _save_steps(tmp_path, [1, 2])
    f = tmp_path / "step_00000002" / "rank0.bin"
    raw = bytearray(f.read_bytes())
    raw[fmt.ALIGN + 5] ^= 0xFF  # inside the second chunk
    f.write_bytes(bytes(raw))
    logs = []
    model, opt, sched = _toy()
    res = Checkpointer(tmp_path, log=logs.append).load(model, opt, sched)
    assert res is not None and res.step == 1
    assert len(res.skipped) == 1 and "checksum mismatch" in res.skipped[0]
    assert any("skipping step_00000002" in m for m in logs)


@pytest.mark.parametrize("damage", ["truncate", "delete_rank", "garble_manifest"])
def test_damaged_latest_falls_back(tmp_path, damage):
    _save_steps(tmp_path, [1, 2])
    d = tmp_path / "step_00000002"
    if damage == "truncate":
        with open(d / "rank0.bin", "r+b") as f:
            f.truncate(100)
    elif damage == "delete_rank":
        (d / "rank0.bin").unlink()
    else:
        (d / "manifest.json").write_text('{"format": "phoenix-ckpt", "vers')
    model, opt, sched = _toy()
    res = Checkpointer(tmp_path, log=lambda m: None).load(model, opt, sched)
    assert res is not None and res.step == 1 and res.skipped


def test_all_corrupt_returns_none_and_touches_nothing(tmp_path):
    _save_steps(tmp_path, [1])
    (tmp_path / "step_00000001" / "rank0.bin").write_bytes(b"")
    model, opt, sched = _toy(seed=7)
    before = _params(model)
    assert Checkpointer(tmp_path, log=lambda m: None).load(model, opt, sched) is None
    for n, p in _params(model).items():
        assert torch.equal(p, before[n])
    assert len(opt.state) == 0


def test_directory_without_manifest_is_ignored(tmp_path):
    _save_steps(tmp_path, [1])
    junk = tmp_path / "step_00000005"
    junk.mkdir()
    (junk / "rank0.bin").write_bytes(b"\0" * 10)
    model, opt, sched = _toy()
    res = Checkpointer(tmp_path).load(model, opt, sched)
    assert res is not None and res.step == 1 and not res.skipped


def test_retention_keeps_last_k_and_cleans_old_partials(tmp_path):
    (tmp_path / "step_00000000").mkdir(parents=True)  # a crashed save, older than everything
    _save_steps(tmp_path, [1, 2, 3, 4, 5], keep=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "LATEST",
        "step_00000004",
        "step_00000005",
    ]


def test_mismatched_config_or_model_is_an_error_not_a_fallback(tmp_path):
    model, opt, sched = _trained(1)
    Checkpointer(tmp_path).save(1, model, opt, sched, config_hash="aaa")
    with pytest.raises(ValueError, match="config hash"):
        Checkpointer(tmp_path).load(model, opt, sched, config_hash="bbb")
    wider = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 3))
    with pytest.raises(ValueError, match="global shape"):
        Checkpointer(tmp_path).load(wider, torch.optim.AdamW(wider.parameters()))
    other = torch.nn.Sequential(torch.nn.Linear(8, 3))
    with pytest.raises(ValueError, match="mismatch"):
        Checkpointer(tmp_path).load(other, torch.optim.AdamW(other.parameters()))


def test_load_exact_step(tmp_path):
    _save_steps(tmp_path, [1, 2, 3])
    model, opt, sched = _toy()
    assert Checkpointer(tmp_path).load(model, opt, sched, step=2).step == 2
    with pytest.raises(FileNotFoundError):
        Checkpointer(tmp_path).load(model, opt, sched, step=9)


def test_resave_replaces_stale_directory(tmp_path):
    stale = tmp_path / "step_00000003"
    stale.mkdir(parents=True)
    (stale / "rank0.bin.tmp").write_bytes(b"junk")
    _save_steps(tmp_path, [3])
    assert set(os.listdir(stale)) == {"rank0.bin", "manifest.json"}


def test_bf16_and_int_tensors_round_trip(tmp_path):
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(5, 3).to(torch.bfloat16))
            self.register_buffer("count", torch.arange(7, dtype=torch.int64))

    m = M()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    Checkpointer(tmp_path).save(1, m, opt)
    m2 = M()
    Checkpointer(tmp_path).load(m2, torch.optim.SGD(m2.parameters(), lr=0.1))
    assert torch.equal(m.w, m2.w) and m2.w.dtype == torch.bfloat16
    assert torch.equal(m.count, m2.count)


def test_saving_an_older_step_never_deletes_it_and_drops_the_newer_timeline(tmp_path):
    _save_steps(tmp_path, [100, 200, 300], keep=3)
    logs = []
    model, opt, sched = _toy()
    Checkpointer(tmp_path, keep=3, log=logs.append).save(10, model, opt, sched)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["LATEST", "step_00000010"]
    assert (tmp_path / "LATEST").read_text().strip() == "step_00000010"
    assert sum("newer than step_00000010" in m for m in logs) == 3
    assert Checkpointer(tmp_path).load(model, opt, sched).step == 10


def test_resaving_a_committed_step_keeps_it_until_the_new_one_commits(tmp_path):
    _save_steps(tmp_path, [1, 2])
    seen = []

    def fault(point):
        if point == "before_manifest":  # old step 2 moved aside, new one not committed yet
            seen.append(sorted(p.name for p in tmp_path.iterdir()))

    model, opt, sched = _trained(5, seed=4)
    Checkpointer(tmp_path, fault=fault, log=lambda m: None).save(2, model, opt, sched)
    assert ".replaced-step_00000002" in seen[0]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "LATEST",
        "step_00000001",
        "step_00000002",
    ]
    m2, o2, s2 = _toy()
    Checkpointer(tmp_path).load(m2, o2, s2)
    for n, p in model.named_parameters():  # the new step 2, not the old one
        assert torch.equal(p, dict(m2.named_parameters())[n])


def test_malformed_manifest_entry_is_a_fallback_not_a_crash(tmp_path):
    _save_steps(tmp_path, [1, 2])
    mp_ = tmp_path / "step_00000002" / "manifest.json"
    m = json.loads(mp_.read_text())
    del m["tensors"]["model/0.weight"]["chunks"][0]["checksum"]
    mp_.write_text(json.dumps(m))
    model, opt, sched = _toy()
    res = Checkpointer(tmp_path, log=lambda m: None).load(model, opt, sched)
    assert res.step == 1 and "KeyError" in res.skipped[0]


# ----------------------------------------------------------------------------- crash points


def _crash_child(root, point):
    torch.set_num_threads(1)

    def fault(p):
        if p == point:
            os._exit(17)

    model, opt, sched = _toy()
    _step(model, opt, sched, 0)
    Checkpointer(root, log=lambda m: None).save(1, model, opt, sched)
    _step(model, opt, sched, 1)
    Checkpointer(root, fault=fault, log=lambda m: None).save(2, model, opt, sched)
    os._exit(0)


@pytest.mark.parametrize("point", FAULT_POINTS)
def test_crash_at_each_point_lands_on_latest_committed(tmp_path, point):
    proc = mp.get_context("spawn").Process(target=_crash_child, args=(str(tmp_path), point))
    proc.start()
    proc.join(60)
    assert proc.exitcode == 17
    committed = point in ("after_manifest", "after_latest")
    model, opt, sched = _toy()
    res = Checkpointer(tmp_path, log=lambda m: None).load(model, opt, sched)
    assert res is not None and res.step == (2 if committed else 1)
    if point == "after_manifest":  # LATEST is one save behind; the scan still finds step 2
        assert (tmp_path / "LATEST").read_text().strip() == "step_00000001"
    # The next save succeeds over whatever the crash left behind.
    _step(model, opt, sched, 5)
    Checkpointer(tmp_path, log=lambda m: None).save(3, model, opt, sched)
    assert Checkpointer(tmp_path).load(model, opt, sched).step == 3
    assert not list(tmp_path.glob("*/*.tmp"))


def test_reseed_is_deterministic_and_differs_per_rank():
    from phoenix.ckpt.state import reseed_rng

    def draws(seed, step, rank):
        reseed_rng(seed, step, rank)
        return (random.random(), float(np.random.rand()), float(torch.rand(())))

    assert draws(1, 10, 0) == draws(1, 10, 0)
    assert draws(1, 10, 0) != draws(1, 10, 1)
    assert draws(1, 10, 0) != draws(1, 11, 0)
