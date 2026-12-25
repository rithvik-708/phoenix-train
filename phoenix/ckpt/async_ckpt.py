"""Async checkpointer: the training loop blocks only for the snapshot (SPEC §3.2, week 5).

save() on the training thread:
  1. backpressure: if this rank's previous save is still being persisted, block until it
     finishes ("block") or skip this save on every rank ("skip": one all-reduce so the ranks
     agree; a save written by some ranks only could never commit);
  2. plan: the byte layout of this rank's file, computed once and reused while the tensors'
     shapes, dtypes and writers stay the same;
  3. snapshot: copy every chunk this rank writes into the staging buffer at its file offset
     (GPU: non_blocking copies on a side stream into a pinned buffer, then wait for the event),
     and capture the JSON state and RNG as of this step;
  4. hand the save to this rank's writer process and return.
The writer persists the file and its record into an in-flight directory; rank 0's writer
commits (phoenix/ckpt/writer.py). No collective runs per save in "block" mode, and nothing runs
on a background thread except reading the writer's replies.

The staging buffer is reused, so a snapshot never starts while the writer may still be reading
it: at most one save is in flight per rank (both backpressure modes guarantee it).
"""

from __future__ import annotations

import contextlib
import json
import mmap
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch

import phoenix
from phoenix.ckpt import commit as cm
from phoenix.ckpt import format as fmt
from phoenix.ckpt import writer as wr
from phoenix.ckpt.checkpointer import Checkpointer, LoadResult, SaveStats, _default_log
from phoenix.ckpt.state import TensorEntry, rng_state

BACKPRESSURE = ("block", "skip")
# Where staging buffers live (default /dev/shm). Containers often cap /dev/shm at 64 MB.
STAGING_DIR_ENV = "PHOENIX_STAGING_DIR"


@contextlib.contextmanager
def _nvtx(name: str) -> Iterator[None]:
    """An NVTX range for nsys timelines (SPEC §3.1); a no-op without CUDA."""
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


class Staging:
    """A host buffer shared with the writer process: a /dev/shm file, unlinked as soon as it is
    created (it lives while a process maps it or holds its descriptor), page-locked with
    cudaHostRegister when the shards are on a GPU so device-to-host copies run at full speed.
    """

    def __init__(self, nbytes: int, rank: int, pin: bool):
        self.nbytes = max(nbytes, fmt.ALIGN)
        base = os.environ.get(STAGING_DIR_ENV) or (
            "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        )
        path = os.path.join(base, f"phoenix-staging-{os.getpid()}-{rank}-{uuid.uuid4().hex[:8]}")
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.unlink(path)
        os.ftruncate(self.fd, self.nbytes)
        self.mm = mmap.mmap(self.fd, self.nbytes)
        self.tensor = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.pinned = False
        if pin:  # not exercised on the CPU-only CI or laptop
            rc = torch.cuda.cudart().cudaHostRegister(self.tensor.data_ptr(), self.nbytes, 0)
            self.pinned = int(rc) == 0

    def view(self, offset: int, t: torch.Tensor) -> torch.Tensor:
        n = t.numel() * t.element_size()
        return self.tensor[offset : offset + n].view(t.dtype).view(t.shape)

    def close(self) -> None:
        if self.pinned:
            torch.cuda.cudart().cudaHostUnregister(self.tensor.data_ptr())
        del self.tensor
        self.mm.close()
        os.close(self.fd)


class _WriterProc:
    def __init__(self, rank: int, staging: Staging, log: Callable[[str], None]):
        env = dict(os.environ)
        src = str(Path(phoenix.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            sys.executable,
            "-m",
            "phoenix.ckpt.writer",
            "--rank",
            str(rank),
            "--fd",
            str(staging.fd),
            "--size",
            str(staging.nbytes),
            "--ppid",
            str(os.getpid()),
        ]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(staging.fd,),
            env=env,
            text=True,
            bufsize=1,
        )
        self.replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader = threading.Thread(
            target=self._read, name=f"ckpt-writer{rank}-reader", daemon=True
        )
        self._reader.start()
        ready = self.replies.get(timeout=60)
        if ready is None or ready.get("op") != "ready":
            raise RuntimeError(f"checkpoint writer for rank {rank} failed to start")
        self.start_ms = (time.perf_counter() - t0) * 1e3
        self.has_plan = False

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.replies.put(json.loads(line))
        self.replies.put(None)  # EOF: the writer exited

    def send(self, msg: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self, timeout: float = 30.0) -> None:
        try:
            self.send({"op": "exit"})
            assert self.proc.stdin is not None
            self.proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


class AsyncCheckpointer(Checkpointer):
    """Same format, load path and commit semantics as Checkpointer; save() returns after the
    snapshot. Call poll() now and then (the trainer does every step), wait() before relying
    on a save being finished, and close() before the process exits."""

    def __init__(
        self,
        root: str | Path,
        keep: int = 3,
        rank: int = 0,
        world_size: int = 1,
        log: Callable[[str], None] = _default_log,
        balanced_dedup: bool = True,
        backpressure: str = "block",
        commit_timeout_s: float = 600.0,
        writer_fault: Callable[[int], dict[str, Any] | None] | None = None,
        pin: bool = True,
        side_stream: bool = True,
        plan_cache: bool = True,
    ):
        super().__init__(root, keep, rank, world_size, log=log, balanced_dedup=balanced_dedup)
        if backpressure not in BACKPRESSURE:
            raise ValueError(f"backpressure must be one of {BACKPRESSURE}, got {backpressure!r}")
        self.backpressure = backpressure
        self.commit_timeout_s = commit_timeout_s
        self.writer_fault = writer_fault
        self.pin, self.side_stream, self.plan_cache = pin, side_stream, plan_cache
        # Names this run's in-flight directories; agreed once here, never per save.
        self.run_id: str = self._broadcast(uuid.uuid4().hex[:8])
        self._seq = 0
        self._inflight: dict[str, Any] | None = None
        self._staging: Staging | None = None
        self._writer: _WriterProc | None = None
        self._plan_sig: tuple[Any, ...] | None = None
        self._plan: dict[str, Any] | None = None
        self._offsets: dict[str, int] = {}
        self._cuda_stream: Any = None
        self.finished: list[dict[str, Any]] = []  # results not yet taken by take_finished()
        self.plan_ms: list[float] = []  # per save: planning time (first save vs cached)

    # ------------------------------------------------------------------ plan
    @staticmethod
    def _signature(entries: list[TensorEntry]) -> tuple[Any, ...]:
        return tuple(
            (
                e.key,
                tuple(e.local.shape),
                str(e.local.dtype),
                tuple(e.global_shape),
                tuple(e.global_offsets),
                e.placement,
                e.write,
            )
            for e in entries
        )

    def _make_plan(self, entries: list[TensorEntry]) -> None:
        name = f"rank{self.rank}.bin"
        chunks: dict[str, dict[str, Any]] = {}
        meta: dict[str, dict[str, Any]] = {}
        offsets: dict[str, int] = {}
        offset = 0
        for e in entries:
            meta[e.key] = {
                "global_shape": e.global_shape,
                "dtype": fmt.dtype_name(e.local.dtype),
                "placement": e.placement,
            }
            if not e.write:
                continue
            nbytes = e.local.numel() * e.local.element_size()
            start = fmt.align_up(offset)
            offsets[e.key] = start
            chunks[e.key] = {
                "rank": self.rank,
                "file": name,
                "byte_offset": start,
                "nbytes": nbytes,
                "global_offsets": e.global_offsets,
                "local_shape": list(e.local.shape),
            }
            offset = start + nbytes
        self._plan = {"file": name, "nbytes": offset, "chunks": chunks, "meta": meta}
        self._offsets = offsets

    def _ensure_writer(self, pin: bool) -> _WriterProc:
        assert self._plan is not None
        need = self._plan["nbytes"]
        if self._staging is None or self._staging.nbytes < need:
            if self._writer is not None:
                self._writer.stop()
                self._writer = None
            if self._staging is not None:
                self._staging.close()
            self._staging = Staging(need, self.rank, pin)
        if self._writer is None or not self._writer.alive():
            self._writer = _WriterProc(self.rank, self._staging, self._log_fn)
            self._log(
                f"writer started (pid {self._writer.proc.pid}, {self._writer.start_ms:.0f} ms)"
            )
        if not self._writer.has_plan:
            self._writer.send({"op": "plan", "plan": self._plan})
            self._writer.has_plan = True
        return self._writer

    # ------------------------------------------------------------------ save
    def save(
        self,
        step: int,
        model: torch.nn.Module,
        opt: torch.optim.Optimizer,
        sched: Any = None,
        state: dict[str, Any] | None = None,
        config_hash: str = "",
    ) -> SaveStats:
        t0 = time.perf_counter()
        self.poll()
        if self.backpressure == "skip":
            if not self._all_ok(self._inflight is None):
                self._log(f"skipping save at step {step}: previous save still in flight")
                ms = (time.perf_counter() - t0) * 1e3
                return SaveStats(step, self.root, ms, 0.0, 0.0, 0.0, 0, wait_ms=ms, skipped=True)
        elif self._inflight is not None:
            self.wait()
        t_wait = time.perf_counter()

        entries = self.entries(model, opt)
        sig = self._signature(entries)
        if sig != self._plan_sig or not self.plan_cache:
            if self._plan_sig is not None and sig != self._plan_sig:
                self._log("tensor layout changed: re-planning the checkpoint layout")
            self._make_plan(entries)
            self._plan_sig = sig
            if self._writer is not None:
                self._writer.has_plan = False
        t_plan = time.perf_counter()
        self.plan_ms.append((t_plan - t_wait) * 1e3)
        on_gpu = any(e.local.is_cuda for e in entries)
        writer = self._ensure_writer(pin=on_gpu and self.pin)

        with _nvtx("ckpt/snapshot"):
            self._snapshot_into_staging(entries, on_gpu)
        rng = rng_state()
        full_state = self.json_state(step, model, opt, sched, state)
        t1 = time.perf_counter()

        self._seq += 1
        d = self.root / cm.inflight_name(self.run_id, self._seq, step)
        job: dict[str, Any] = {
            "op": "save",
            "seq": self._seq,
            "step": step,
            "dir": str(d),
            "root": str(self.root),
            "rng": rng,
            "fault": self.writer_fault(self._seq) if self.writer_fault else None,
            "coord": None,
        }
        if self.rank == 0:
            job["coord"] = {
                "state": full_state,
                "config_hash": config_hash,
                "world_size": self.world_size,
                "keep": self.keep,
                "run_id": self.run_id,
                "timeout_s": self.commit_timeout_s,
            }
        self.root.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(BrokenPipeError, OSError):  # a dead writer: poll() reports it
            writer.send(job)
        self._inflight = {"seq": self._seq, "step": step, "dir": d, "unix": time.time(), "t0": t0}
        assert self._plan is not None
        return SaveStats(
            step=step,
            path=d,
            blocking_ms=(t1 - t0) * 1e3,
            snapshot_ms=(t1 - t_plan) * 1e3,
            persist_ms=0.0,
            commit_ms=0.0,
            bytes_written=self._plan["nbytes"],
            wait_ms=(t_wait - t0) * 1e3,
        )

    @torch.no_grad()
    def _snapshot_into_staging(self, entries: list[TensorEntry], on_gpu: bool) -> None:
        assert self._staging is not None
        st = self._staging
        if not on_gpu:
            for e in entries:
                if e.write:
                    st.view(self._offsets[e.key], e.local).copy_(e.local.detach())
            return
        # GPU: copies on a side stream, ordered after the optimizer step already queued on the
        # current stream; return once they completed. side_stream=False (E2 ablation) issues
        # them on the current stream instead.
        if not self.side_stream:
            s = torch.cuda.current_stream()
        else:
            if self._cuda_stream is None:
                self._cuda_stream = torch.cuda.Stream()
            s = self._cuda_stream
            s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for e in entries:
                if e.write:
                    st.view(self._offsets[e.key], e.local).copy_(
                        e.local.detach(), non_blocking=True
                    )
            ev = torch.cuda.Event()
            ev.record(s)
        ev.synchronize()

    # ------------------------------------------------------------------ progress
    def _finish(self, res: dict[str, Any]) -> None:
        inf = self._inflight
        assert inf is not None
        res["durable_ms"] = (res.get("unix", time.time()) - inf["unix"]) * 1e3
        if res["status"] not in ("written", "committed"):
            self._log(
                f"save of step {inf['step']} (seq {inf['seq']}) {res['status']}"
                + (f": {res['error']}" if "error" in res else "")
            )
        self.finished.append(res)
        self._inflight = None

    def _writer_died(self) -> None:
        inf = self._inflight
        assert inf is not None and self._writer is not None
        code = self._writer.proc.returncode
        d: Path = inf["dir"]
        try:  # tell rank 0's writer not to wait for this rank
            d.mkdir(parents=True, exist_ok=True)
            (d / wr.failed_name(self.rank)).write_text(f"writer exited with code {code}\n")
        except OSError:
            pass
        self._writer = None  # respawned at the next save
        self._finish(
            {
                "op": "done",
                "seq": inf["seq"],
                "step": inf["step"],
                "status": "writer_died",
                "error": f"exit code {code}",
            }
        )

    def _drain(self, block: bool, timeout: float | None) -> None:
        if self._inflight is None or self._writer is None:
            if self._inflight is not None:  # no writer: it was never started or died earlier
                self._finish(
                    {
                        "op": "done",
                        "seq": self._inflight["seq"],
                        "step": self._inflight["step"],
                        "status": "writer_died",
                    }
                )
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._inflight is not None:
            try:
                wait = 0.5 if block else 0.0
                if deadline is not None:
                    wait = max(0.0, min(wait, deadline - time.monotonic()))
                msg = self._writer.replies.get(block=block, timeout=wait if block else None)
            except queue.Empty:
                if not self._writer.alive():
                    self._writer.proc.wait()
                    while not self._writer.replies.empty():  # a reply racing the exit
                        m = self._writer.replies.get()
                        if m is not None and m.get("seq") == self._inflight["seq"]:
                            self._finish(m)
                            return
                    self._writer_died()
                    return
                if not block or (deadline is not None and time.monotonic() >= deadline):
                    return
                continue
            if msg is None:
                self._writer.proc.wait()
                self._writer_died()
                return
            if msg.get("op") == "done" and msg.get("seq") == self._inflight["seq"]:
                self._finish(msg)

    def poll(self) -> None:
        """Non-blocking: collect a finished save (or a dead writer) if there is one."""
        self._drain(block=False, timeout=None)

    def wait(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Block until this rank's in-flight save is finished (rank 0: committed or abandoned).
        Returns its result, or None if nothing was in flight."""
        if self._inflight is None:
            return None
        self._drain(block=True, timeout=timeout)
        return self.finished[-1] if self._inflight is None and self.finished else None

    def take_finished(self) -> list[dict[str, Any]]:
        out, self.finished = self.finished, []
        return out

    @property
    def in_flight(self) -> bool:
        return self._inflight is not None

    def load(self, *args: Any, **kwargs: Any) -> LoadResult | None:
        self.wait()
        return super().load(*args, **kwargs)

    def close(self) -> None:
        """Finish the in-flight save, stop the writer and free the staging buffer."""
        self.wait()
        if self._writer is not None:
            self._writer.stop()
            self._writer = None
        if self._staging is not None:
            self._staging.close()
            self._staging = None
