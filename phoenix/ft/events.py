"""The run's event log: one JSON object per line in <out>/events.jsonl.

Several processes append to it: the supervisor, the chaos injector, the trainer's rank 0 and,
when it fires, any rank's watchdog. Each record is a single O_APPEND write of one short line,
so concurrent writers never interleave within a line. Every record has `t` (unix seconds),
`src` (who wrote it) and `event`. Goodput accounting (phoenix.chaos.goodput) reads it back
together with metrics.jsonl.

Standard library only.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

# Environment set by the supervisor for its workers.
EVENTS_ENV = "PHOENIX_EVENTS"  # path of events.jsonl
ATTEMPT_ENV = "PHOENIX_ATTEMPT"  # supervisor launch index, 0-based
LAUNCH_T_ENV = "PHOENIX_LAUNCH_T"  # unix time the supervisor started torchrun
PIDDIR_ENV = "PHOENIX_PIDDIR"  # where ranks write rank{r}.pid for the chaos injector


def emit(path: str | Path | None, src: str, event: str, **fields: Any) -> dict[str, Any]:
    """Append one record (best effort: an event log that can't be written never stops
    training). Returns the record."""
    rec = {"t": time.time(), "src": src, "event": event, **fields}
    if path is None:
        return rec
    line = (json.dumps(rec, default=str) + "\n").encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except OSError:
        pass
    return rec


def read(path: str | Path) -> list[dict[str, Any]]:
    """Every intact record, in file order (a SIGKILL can tear at most the last line)."""
    out: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def attempt_id() -> str:
    """This worker's attempt: supervisor launch index, plus torchrun's in-agent restart count
    when torchrun itself restarted the group ("3" or "3.1")."""
    a = os.environ.get(ATTEMPT_ENV, "0")
    rc = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    return a if rc in ("", "0") else f"{a}.{rc}"


def process_start_time() -> float | None:
    """Unix time this process was created (Linux /proc; 10 ms resolution), or None."""
    try:
        with open("/proc/self/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        start_ticks = int(fields[19])  # field 22 overall: starttime, in clock ticks since boot
        with open("/proc/stat") as f:
            btime = next(int(x.split()[1]) for x in f if x.startswith("btime "))
        return btime + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None
