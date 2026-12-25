"""The faults themselves, aimed at a running Supervisor by pid (never by pattern match).

Every fault logs a "fault" event first, with what it hit, so the verification and goodput
accounting can match each failure to its cause.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import threading
import time
from pathlib import Path
from typing import Any

from phoenix.ckpt import format as fmt
from phoenix.ft import events
from phoenix.ft.supervisor import Supervisor, read_latest

WRITER_MODULE = "phoenix.ckpt.writer"


def _proc_children(ppid: int, needle: str) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            if int(stat.rsplit(")", 1)[1].split()[1]) != ppid:
                continue
            if needle.encode() in (d / "cmdline").read_bytes():
                out.append(int(d.name))
        except (OSError, ValueError, IndexError):
            continue
    return out


def flip_byte(path: Path, offset: int) -> tuple[int, int]:
    with open(path, "r+b") as f:
        f.seek(offset)
        old = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([old ^ 0xFF]))
        f.flush()
        os.fsync(f.fileno())
    return old, old ^ 0xFF


class Injector:
    def __init__(
        self,
        sup: Supervisor,
        enospc_flag: Path,
        hang_rank: int | None = None,
        diskfull_s: float | None = None,
    ) -> None:
        self.sup = sup
        self.ckpt = sup.ckpt_dir
        self.enospc_flag = enospc_flag
        self.hang_rank = hang_rank  # first hang targets this rank (rank 0 is the hard case)
        self.diskfull_s = diskfull_s
        self._timers: list[threading.Timer] = []

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        return events.emit(
            self.sup.events_path,
            "chaos",
            "fault",
            kind=kind,
            attempt=str(self.sup.attempt),
            world_size=self.sup.world_size,
            latest=read_latest(self.ckpt),
            **fields,
        )

    # ------------------------------------------------------------------ helpers
    def _pick_rank(self, rng: random.Random) -> tuple[int, int]:
        pids = self.sup.live_pids()
        if not pids:
            raise RuntimeError("no live ranks to target")
        r = rng.choice(sorted(pids))
        return r, pids[r]

    def _kill(self, pid: int) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)

    # ------------------------------------------------------------------ faults
    def crash(self, rng: random.Random) -> dict[str, Any]:
        r, pid = self._pick_rank(rng)
        rec = self.emit("crash", rank=r, pid=pid)
        self._kill(pid)
        return rec

    def hang(self, rng: random.Random) -> dict[str, Any]:
        if self.sup.world_size == 1:
            # A stopped single rank stops its own watchdog, and there is no peer to notice.
            raise RuntimeError("a hang at W=1 can't be detected: no peer watchdog")
        pids = self.sup.live_pids()
        if self.hang_rank is not None and self.hang_rank in pids:
            r, pid = self.hang_rank, pids[self.hang_rank]
            self.hang_rank = None
        else:
            r, pid = self._pick_rank(rng)
        rec = self.emit("hang", rank=r, pid=pid)
        os.kill(pid, signal.SIGSTOP)
        return rec

    def lose_gpu(self, rng: random.Random) -> dict[str, Any]:
        w = self.sup.world_size
        new = w - 1 if w > self.sup.min_nproc else self.sup.nproc0
        why = "lost a GPU" if new < w else "replacement GPUs back"
        r, pid = self._pick_rank(rng)  # first: a failed injection must change nothing
        self.sup.request_world_size(new, f"chaos: {why}")
        rec = self.emit("lose_gpu", rank=r, pid=pid, new_world_size=new, note=why)
        self._kill(pid)
        return rec

    def corrupt(self, rng: random.Random) -> dict[str, Any]:
        """Flip one byte inside a non-empty chunk of the newest committed checkpoint (not in
        alignment padding, where no checksum would see it), then crash a rank so the
        restart has to load it."""
        step = read_latest(self.ckpt)
        if step is None:
            raise RuntimeError("no committed checkpoint to corrupt yet")
        d = self.ckpt / fmt.step_dir_name(step)
        manifest = json.loads((d / fmt.MANIFEST).read_text())
        chunks = [
            (k, c)
            for k, t in sorted(manifest["tensors"].items())
            for c in t["chunks"]
            if c["nbytes"] > 0
        ]
        key, c = rng.choice(chunks)
        off = c["byte_offset"] + rng.randrange(c["nbytes"])
        old, new = flip_byte(d / c["file"], off)
        r, pid = self._pick_rank(rng)
        rec = self.emit(
            "corrupt", step=step, tensor=key, file=c["file"], offset=off, rank=r, pid=pid
        )
        self._kill(pid)
        return rec

    def writer(self, rng: random.Random, timeout_s: float = 120.0) -> dict[str, Any]:
        """SIGKILL one rank's checkpoint writer once its in-flight rank file reaches a random
        byte offset. The injector polls the file size every millisecond, so on a small model,
        whose rank file is written in a few milliseconds, the kill usually lands during the
        fsync. `bytes_at_kill` records where it landed. `mid_persist` is False if the writer
        renamed the file between the size check and the kill: then that save may still commit,
        and the dead writer is only replaced at the next save."""
        r, pid = self._pick_rank(rng)
        prev = read_latest(self.ckpt)
        full = None
        if prev is not None:
            f = self.ckpt / fmt.step_dir_name(prev) / f"rank{r}.bin"
            full = f.stat().st_size if f.exists() else None
        target = rng.randrange(max(1, full or (1 << 20)))
        deadline = time.monotonic() + timeout_s
        stale = set(self.ckpt.glob(".inflight-*"))  # leftovers of abandoned saves: not ours
        wpid = None
        while time.monotonic() < deadline:
            # Resolve the writer's pid ahead of time (it changes only when a writer dies), so
            # the kill follows the size check within microseconds.
            if wpid is None or not Path(f"/proc/{wpid}").exists():
                found = _proc_children(pid, WRITER_MODULE)
                wpid = found[0] if found else None
            for d in self.ckpt.glob(".inflight-*") if wpid else ():
                if d in stale:
                    continue
                tmp = d / f"rank{r}.bin.tmp"
                try:
                    size = tmp.stat().st_size
                except OSError:
                    continue
                if size < target:
                    continue
                assert wpid is not None
                self._kill(wpid)
                rec = self.emit(
                    "writer",
                    rank=r,
                    pid=wpid,
                    inflight=d.name,
                    target_byte=target,
                    bytes_at_kill=size,
                    expected_bytes=full,
                    mid_persist=tmp.exists(),
                )
                return rec
            if pid not in self.sup.live_pids().values():
                raise RuntimeError(f"rank {r} went away while waiting for its writer")
            time.sleep(0.001)
        raise RuntimeError(f"no save of rank {r} reached byte {target} in {timeout_s:.0f}s")

    def diskfull(self, rng: random.Random, duration_s: float) -> dict[str, Any]:
        """Checkpoint writes fail with ENOSPC for duration_s (see phoenix.fsutil)."""
        self.enospc_flag.parent.mkdir(parents=True, exist_ok=True)
        self.enospc_flag.write_text("full\n")
        rec = self.emit("diskfull", duration_s=duration_s)

        def clear() -> None:
            self.enospc_flag.unlink(missing_ok=True)
            events.emit(self.sup.events_path, "chaos", "diskfull_end")

        t = threading.Timer(duration_s, clear)
        t.daemon = True
        t.start()
        self._timers.append(t)
        return rec

    def close(self) -> None:
        for t in self._timers:
            if t.is_alive():
                t.cancel()
                self.enospc_flag.unlink(missing_ok=True)
                events.emit(self.sup.events_path, "chaos", "diskfull_end")
