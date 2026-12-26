"""Checkpoint writer process: persist and commit outside the trainer (SPEC §3.2, week 5).

One per rank, started once by AsyncCheckpointer as `python -m phoenix.ckpt.writer`. It never
imports torch: it starts in tens of milliseconds, holds no CUDA context, and shares no GIL with
the trainer.

The staging buffer is a /dev/shm file the trainer created and unlinked at once; the writer gets
its descriptor through `pass_fds`. Nothing is left in /dev/shm when both processes are gone, even
after SIGKILL. The buffer is laid out exactly like this rank's `.bin` file, so persisting is one
sequential write of the buffer plus a checksum per chunk.

Protocol: JSON lines. stdin carries {"op": "plan" | "save" | "exit"}; stdout carries
{"op": "ready"} once, then one {"op": "done", "seq", "status", ...} per save. status is
"written" (rank > 0: file and record in place), "committed" or "abandoned" (rank 0, the
coordinator), or "error". Diagnostics go to stderr.

Per save, in the in-flight directory `<root>/.inflight-<run>-<seq>-step_X/`:
  1. rank{r}.bin.tmp, fsync, rename to rank{r}.bin, fsync the directory;
  2. rank{r}.json: this rank's record (chunk table with checksums, RNG), written atomically.
Rank 0 then waits for every rank{r}.json (or a rank{r}.failed marker, or the timeout), writes
manifest.json into the in-flight directory, renames it to step_X (the commit point), updates
LATEST and runs retention.

The writer exits when stdin closes, and the kernel kills it if the trainer dies
(PR_SET_PDEATHSIG), so an orphan never finishes a save that the restarted run is redoing.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import mmap
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

from phoenix.ckpt import commit as cm
from phoenix.ckpt import format as fmt
from phoenix.fsutil import atomic_write_bytes, check_disk_fault, fsync_dir

PIECE = 4 << 20  # write granularity; kill_at_byte faults land inside a piece

# Crash points inside one save, in order. Byte offsets inside the rank file come first
# (fault {"kill_at_byte": n}); these named points follow.
POINTS = (
    "after_rank_tmp",  # tmp written and fsynced, not renamed
    "after_rank_file",  # rank{r}.bin in place
    "after_record",  # rank{r}.json in place
    "before_manifest",  # rank 0: every record present
    "after_manifest",  # rank 0: manifest in the in-flight dir, not yet renamed
    "before_rename",  # rank 0: an old committed step_X moved aside, rename not done
    "after_rename",  # rank 0: committed
    "after_latest",  # rank 0: LATEST updated, retention not run
)
COMMITTED_AFTER = "after_rename"  # a crash at or after this point leaves the save committed

FAULT_EXIT = 17


def record_name(rank: int) -> str:
    return f"rank{rank}.json"


def failed_name(rank: int) -> str:
    return f"rank{rank}.failed"


def _log(rank: int, msg: str) -> None:
    print(f"[ckpt writer{rank}] {msg}", file=sys.stderr, flush=True)


def _discard(d: Path) -> None:
    """Delete an in-flight dir rank 0 gave up on. Other ranks' writers may still be writing
    into it: one with its file open keeps writing and fails at the rename or record write, one
    that has not opened it yet fails at the open. Either reports the save as abandoned by rank
    0. A writer that only starts afterwards recreates the dir; the next commit's retention pass
    removes that."""
    shutil.rmtree(d, ignore_errors=True)


def _set_pdeathsig(ppid: int) -> None:
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        pass  # not glibc Linux: rely on stdin EOF
    if os.getppid() != ppid:  # the parent died before prctl took effect
        os._exit(1)


class Writer:
    def __init__(self, rank: int, buf: mmap.mmap, out: Any):
        self.rank = rank
        self.buf = memoryview(buf)
        self.out = out
        self.plan: dict[str, Any] | None = None

    def reply(self, msg: dict[str, Any]) -> None:
        self.out.write(json.dumps(msg) + "\n")
        self.out.flush()

    def point(self, fault: dict[str, Any] | None, name: str) -> None:
        if fault and fault.get("kill_at") == name:
            os._exit(FAULT_EXIT)

    # -------------------------------------------------------------------------- persist
    def write_rank_file(self, d: Path, fault: dict[str, Any] | None) -> dict[str, Any]:
        assert self.plan is not None
        name, total = self.plan["file"], self.plan["nbytes"]
        kill_at = fault.get("kill_at_byte") if fault else None
        tmp = d / (name + ".tmp")
        with open(tmp, "wb") as f:
            pos = 0
            while pos < total:
                end = min(pos + PIECE, total)
                if kill_at is not None and pos <= kill_at < end:
                    f.write(self.buf[pos:kill_at])
                    f.flush()
                    os._exit(FAULT_EXIT)
                check_disk_fault()
                f.write(self.buf[pos:end])
                pos = end
            if kill_at is not None and kill_at == total:
                f.flush()
                os._exit(FAULT_EXIT)
            f.flush()
            os.fsync(f.fileno())
        self.point(fault, "after_rank_tmp")
        os.replace(tmp, d / name)
        fsync_dir(d)
        self.point(fault, "after_rank_file")
        chunks = {}
        for key, c in self.plan["chunks"].items():
            mv = self.buf[c["byte_offset"] : c["byte_offset"] + c["nbytes"]]
            chunks[key] = {**c, "checksum": fmt.checksum(mv)}
        return {
            "rank": self.rank,
            "file": name,
            "nbytes": total,
            "chunks": chunks,
            "meta": self.plan["meta"],
        }

    # -------------------------------------------------------------------------- commit (rank 0)
    def wait_records(self, d: Path, world: int, timeout_s: float) -> list[dict[str, Any]] | str:
        deadline = time.monotonic() + timeout_s
        pause = 0.002
        while True:
            for r in range(world):
                if (d / failed_name(r)).exists():
                    return f"rank {r} failed: {(d / failed_name(r)).read_text().strip()}"
            if all((d / record_name(r)).exists() for r in range(world)):
                return [json.loads((d / record_name(r)).read_text()) for r in range(world)]
            if time.monotonic() > deadline:
                missing = [r for r in range(world) if not (d / record_name(r)).exists()]
                return f"timed out after {timeout_s:.0f}s waiting for ranks {missing}"
            time.sleep(pause)
            pause = min(pause * 2, 0.05)

    def commit(self, job: dict[str, Any], d: Path, fault: dict[str, Any] | None) -> str:
        co = job["coord"]
        got = self.wait_records(d, co["world_size"], co["timeout_s"])
        if isinstance(got, str):
            _log(self.rank, f"abandoning step {job['step']} (seq {job['seq']}): {got}")
            _discard(d)
            return "abandoned"
        self.point(fault, "before_manifest")
        manifest = cm.build_manifest(got, co["state"], co["config_hash"], co["world_size"])
        cm.write_manifest(d, manifest)
        self.point(fault, "after_manifest")
        root = Path(job["root"])
        cm.publish(
            root, d, job["step"], lambda m: _log(self.rank, m), lambda p: self.point(fault, p)
        )
        cm.update_latest(root, job["step"])
        self.point(fault, "after_latest")
        run_id, seq = co["run_id"], job["seq"]
        cm.retain(
            root,
            co["keep"],
            job["step"],
            lambda m: _log(self.rank, m),
            inflight_live=lambda run, s: run == run_id and s > seq,
        )
        return "committed"

    # -------------------------------------------------------------------------- one save
    def save(self, job: dict[str, Any]) -> dict[str, Any]:
        fault = job.get("fault")
        t0 = time.perf_counter()
        if fault and fault.get("delay_s"):
            time.sleep(fault["delay_s"])
        d = Path(job["dir"])
        d.mkdir(parents=True, exist_ok=True)
        record = self.write_rank_file(d, fault)
        record["rng"] = job["rng"]
        atomic_write_bytes(d / record_name(self.rank), json.dumps(record).encode())
        self.point(fault, "after_record")
        t1 = time.perf_counter()
        status = self.commit(job, d, fault) if job.get("coord") else "written"
        t2 = time.perf_counter()
        return {
            "op": "done",
            "seq": job["seq"],
            "step": job["step"],
            "status": status,
            "persist_ms": (t1 - t0) * 1e3,
            "commit_ms": (t2 - t1) * 1e3,
            "bytes": record["nbytes"],
            "unix": time.time(),
        }

    def serve(self, lines: Any) -> None:
        self.reply({"op": "ready", "pid": os.getpid()})
        for line in lines:
            msg = json.loads(line)
            if msg["op"] == "exit":
                return
            if msg["op"] == "plan":
                self.plan = msg["plan"]
                if self.plan["nbytes"] > len(self.buf):
                    raise ValueError("plan larger than the staging buffer")
                continue
            try:
                self.reply(self.save(msg))
            except Exception as e:  # report, mark the save failed, keep serving
                d = Path(msg["dir"])
                err = f"{type(e).__name__}: {e}"
                if not msg.get("coord") and not d.exists():
                    # save() made the dir, so only rank 0 giving up can have removed it.
                    err = f"abandoned by rank 0 (in-flight dir removed): {err}"
                _log(self.rank, f"save seq {msg.get('seq')} failed: {err}")
                # A real ENOSPC fails mid-write: give the partial rank file's space back now.
                if self.plan is not None:
                    (d / (self.plan["file"] + ".tmp")).unlink(missing_ok=True)
                if msg.get("coord"):
                    # Nobody else commits this save: free its space now, not at the next
                    # commit's retention pass (on a full disk there may never be one).
                    _discard(d)
                else:
                    # No mkdir: save() made the dir, so if it is gone rank 0 already gave up
                    # and removed it, and recreating it would only leave litter behind.
                    # Created first, then filled: on a full disk an empty marker still counts.
                    with contextlib.suppress(OSError):
                        (d / failed_name(self.rank)).write_text(f"writer error: {err}\n")
                self.reply(
                    {
                        "op": "done",
                        "seq": msg.get("seq"),
                        "step": msg.get("step"),
                        "status": "error",
                        "error": err,
                    }
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--ppid", type=int, required=True)
    a = ap.parse_args()
    _set_pdeathsig(a.ppid)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C goes to the trainer, which drains us
    buf = mmap.mmap(a.fd, a.size, prot=mmap.PROT_READ)
    Writer(a.rank, buf, sys.stdout).serve(sys.stdin)


if __name__ == "__main__":
    main()
