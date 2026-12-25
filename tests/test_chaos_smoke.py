"""The chaos harness end to end, small enough for CI: every fault kind once, 10 s apart, on
the small model at W=2 (min 1). The run's own checks must all pass: each recovery did what it
must, every step read the expected batch, every checkpoint left verifies, nothing survives.
The 30-minute Poisson run is `make chaos` (results/cpu-laptop/chaos_30min.json)."""

import json

import pytest
from _dist import write_small_config

from phoenix.chaos import run
from phoenix.chaos.scenarios import FAULTS

pytestmark = pytest.mark.distributed


def test_every_fault_kind_recovers(tmp_path, small_dataset):
    cfg = write_small_config(tmp_path / "small.yaml", small_dataset)
    out = tmp_path / "chaos"
    rc = run.main(
        [
            "--config", cfg,
            "--nproc", "2", "--min-nproc", "1",
            "--steps", "400", "--ckpt-every", "4",
            "--hang-timeout-s", "4",
            "--pg-timeout-s", "60",
            "--faults", ",".join(FAULTS),
            "--fixed-gap-s", "10", "--start-s", "6",
            "--out", str(out),
            "--oom-score-adj", "0",  # in-process: don't leave pytest itself at 1000
        ]
    )  # fmt: skip
    report = json.loads((out / "chaos_report.json").read_text())
    assert rc == 0, json.dumps(
        {k: report[k] for k in ("checks", "faults", "deferred", "survivors")}, indent=1
    )
    assert sorted(v["kind"] for v in report["faults"]) == sorted(FAULTS)
    assert all(v["ok"] for v in report["faults"])
    g = report["goodput"]
    assert 0 < g["goodput"] < 1 and g["restarts"] >= 4  # crash, hang, corrupt, lose_gpu
    assert {"spawn", "rendezvous", "ckpt_read", "reshard", "first_step"} <= set(
        report["restart_ms_median"]
    )
