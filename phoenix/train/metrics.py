"""Per-step JSONL metrics, written by rank 0 only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TextIO

# Dense bf16 peak FLOP/s per GPU, for MFU. Unknown devices (and CPU) report mfu = null.
PEAK_FLOPS = {
    "A100": 312e12,
    "H100": 989e12,
    "RTX 4090": 165e12,
}


def peak_flops_for(device_name: str | None) -> float | None:
    if not device_name:
        return None
    for key, val in PEAK_FLOPS.items():
        if key in device_name:
            return val
    return None


def mfu(n_params: int, tokens_per_s: float, world_size: int, peak: float | None) -> float | None:
    """6·N FLOPs per token (fwd+bwd, ignoring attention), against the cluster peak."""
    if peak is None:
        return None
    return 6.0 * n_params * tokens_per_s / (peak * world_size)


class JsonlLogger:
    FIELDS = (
        "step",
        "loss",
        "grad_norm",
        "lr",
        "tokens_per_s",
        "step_time_ms",
        "mfu",
        "ckpt_blocking_ms",
        "ckpt_committed_step",
        "ckpt_durable_ms",
        "batch_hash",
        "t",  # unix time at the end of the step (goodput accounting lines runs up by it)
        "attempt",  # which launch computed it (phoenix.ft.events.attempt_id)
    )

    def __init__(self, path: str | Path | None, enabled: bool) -> None:
        self.enabled = enabled and path is not None
        self._f: TextIO | None = None
        if self.enabled:
            assert path is not None
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(p, "a", buffering=1)  # noqa: SIM115 (held open for the run)

    def log(self, record: dict[str, Any]) -> None:
        if not self._f:
            return
        missing = [k for k in self.FIELDS if k not in record]
        if missing:
            raise KeyError(f"metrics record missing fields: {missing}")
        self._f.write(json.dumps(record, sort_keys=False) + "\n")

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None
