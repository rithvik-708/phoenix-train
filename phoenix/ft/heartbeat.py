"""Hang detection: per-step heartbeats in the rendezvous TCPStore, watched from every rank.

A collective timeout alone catches a hang only after the process-group timeout (minutes, and
on NCCL only with async error handling). Here each rank writes its step to the store after
every step, and a watchdog thread on *every* rank polls all ranks' keys. If some rank's value
hasn't changed for `timeout_s`, the watchdog SIGKILLs the silent ranks it can reach (same
host) and exits the process. The supervisor (or torchrun --max-restarts) then restarts the group.

Why every rank and not only rank 0 (the spec's wording): a SIGSTOPped rank 0 freezes its own
watchdog thread, and nothing else would notice. Why the watchdog kills silent peers: torchrun
stops the other workers with SIGTERM and waits 30 s before SIGKILL, and a stopped process
doesn't act on SIGTERM. That 30 s would land in every hang's restart time (measured in
docs/notes/ft-spike.md).

Silence is measured on the watcher's own monotonic clock, from when a key last *changed*, so
clocks on different hosts never need to agree. The watchdog only arms once every rank has
beaten once: startup and checkpoint loading take as long as they take.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

EXIT_HANG = 86  # a watchdog that detected a hang exits with this code


class KV(Protocol):
    """The two TCPStore calls used here (tests pass a dict-backed fake)."""

    def set(self, key: str, value: str) -> None: ...

    def multi_get(self, keys: list[str]) -> list[bytes]: ...

    def check(self, keys: list[str]) -> bool: ...


def key(ns: str, rank: int) -> str:
    return f"{ns}/hb/{rank}"


class Heartbeat:
    def __init__(self, store: KV, ns: str, rank: int) -> None:
        self.store = store
        self.key = key(ns, rank)
        self.host = socket.gethostname()

    def beat(self, step: int) -> None:
        info = {"step": step, "pid": os.getpid(), "host": self.host}
        self.store.set(self.key, json.dumps(info))


@dataclass
class SilenceTracker:
    """Pure bookkeeping: feed it every poll's values, ask who has been silent too long."""

    world_size: int
    timeout_s: float
    last: dict[int, str] = field(default_factory=dict)
    changed_at: dict[int, float] = field(default_factory=dict)

    @property
    def armed(self) -> bool:
        return len(self.last) == self.world_size

    def update(self, values: dict[int, str] | None, now: float) -> list[int]:
        """values: rank -> raw key value for the ranks that have beaten, or None if the store
        couldn't be read (counts as "no change"). Returns the ranks silent for > timeout_s,
        once armed; [] before."""
        if values is not None:
            for r, v in values.items():
                if self.last.get(r) != v:
                    self.last[r] = v
                    self.changed_at[r] = now
        if not self.armed:
            return []
        return sorted(r for r, t in self.changed_at.items() if now - t > self.timeout_s)


class Watchdog(threading.Thread):
    def __init__(
        self,
        store: KV,
        ns: str,
        rank: int,
        world_size: int,
        timeout_s: float,
        interval_s: float = 1.0,
        on_hang: Callable[[list[int], dict[int, dict[str, Any]]], None] | None = None,
    ) -> None:
        super().__init__(name=f"phoenix-watchdog-r{rank}", daemon=True)
        self.store = store
        self.ns = ns
        self.rank = rank
        self.tracker = SilenceTracker(world_size, timeout_s)
        self.interval_s = interval_s
        self.on_hang = on_hang or self.abort
        self._stop_evt = threading.Event()

    def stop(self) -> None:
        self._stop_evt.set()

    def poll(self) -> dict[int, str] | None:
        keys = [key(self.ns, r) for r in range(self.tracker.world_size)]
        try:
            if self.tracker.armed:
                vals = self.store.multi_get(keys)
                return {r: v.decode() for r, v in enumerate(vals)}
            present = {}
            for r, k in enumerate(keys):  # multi_get would block on a missing key
                if self.store.check([k]):
                    present[r] = self.store.multi_get([k])[0].decode()
            return present
        except Exception:  # store unreachable (its host stopped?): no news is no change
            return None

    def run(self) -> None:
        while not self._stop_evt.wait(self.interval_s):
            silent = self.tracker.update(self.poll(), time.monotonic())
            if silent:
                info = {}
                for r in silent:
                    try:
                        info[r] = json.loads(self.tracker.last[r])
                    except ValueError:
                        info[r] = {}
                self.on_hang(silent, info)
                return

    def abort(self, silent: list[int], info: dict[int, dict[str, Any]]) -> None:
        """Default action: SIGKILL the silent ranks on this host (not ourselves), then exit.
        Several ranks' watchdogs fire together and kill each other, so anything that must
        survive (a report) has to happen before this; see Trainer._on_hang."""
        kill_local(silent, info, self.rank)
        os._exit(EXIT_HANG)


def kill_local(silent: list[int], info: dict[int, dict[str, Any]], me: int) -> list[int]:
    """SIGKILL the silent ranks whose heartbeat says they run on this host. Returns pids."""
    host = socket.gethostname()
    killed = []
    for r in silent:
        i = info.get(r, {})
        pid = i.get("pid")
        if r == me or not pid or i.get("host") != host or pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except (ProcessLookupError, PermissionError):
            pass
    return killed
