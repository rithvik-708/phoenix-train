"""When to inject which fault: a seeded Poisson process.

Arrivals follow a Poisson process with mean gap `mtbf_s` (compressed time: minutes, not the
days of a real cluster). Fault *types* are dealt from a deck: every len(kinds) arrivals use
each kind once, in a seeded random order. A plain random choice could leave a kind out of a
30-minute run entirely, and the point of the run is to show recovery from every kind.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

# What each one does, and what must happen (spec 3.5):
FAULTS = {
    "crash": "SIGKILL a random rank -> group restart, resume from the last committed checkpoint",
    "hang": "SIGSTOP a rank -> watchdog fires within hang_timeout_s, restart",
    "writer": "SIGKILL a checkpoint writer mid-persist -> that save is dropped, training goes on",
    "corrupt": "flip a byte in the newest committed checkpoint, then crash a rank -> checksum "
    "fails on load, fall back to the previous checkpoint",
    "diskfull": "checkpoint writes fail with ENOSPC for a while -> saves fail cleanly, "
    "training goes on, an alert is logged",
    "lose_gpu": "relaunch at W-1 (back to full W once at the minimum) -> reshard on load, "
    "same batch hashes",
}

# Faults that end the attempt (the others must *not*).
RESTARTING = ("crash", "hang", "corrupt", "lose_gpu")


@dataclass(frozen=True)
class Fault:
    at_s: float  # seconds after the run starts
    kind: str
    seed: int  # for the fault's own random choices (rank, byte offset, ...)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_kinds(spec: str) -> list[str]:
    kinds = list(FAULTS) if spec == "all" else [k.strip() for k in spec.split(",") if k.strip()]
    bad = [k for k in kinds if k not in FAULTS]
    if bad or not kinds:
        raise ValueError(f"unknown fault kinds {bad}; choose from {sorted(FAULTS)} or 'all'")
    return kinds


def poisson_schedule(
    seed: int,
    mtbf_s: float,
    duration_s: float,
    kinds: list[str],
    start_s: float = 0.0,
) -> list[Fault]:
    """Faults in [start_s, duration_s): exponential gaps with mean mtbf_s, kinds dealt from a
    reshuffled deck. Deterministic in seed."""
    if mtbf_s <= 0:
        raise ValueError("mtbf_s must be positive")
    rng = random.Random(seed)
    out: list[Fault] = []
    deck: list[str] = []
    t = start_s
    while True:
        t += rng.expovariate(1.0 / mtbf_s)
        if t >= duration_s:
            return out
        if not deck:
            deck = list(kinds)
            rng.shuffle(deck)
        out.append(Fault(round(t, 3), deck.pop(), rng.getrandbits(32)))


def fixed_schedule(kinds: list[str], gap_s: float, start_s: float = 0.0) -> list[Fault]:
    """One fault of each kind, gap_s apart, in the order given (the CI smoke run)."""
    return [Fault(start_s + i * gap_s, k, 1000 + i) for i, k in enumerate(kinds)]
