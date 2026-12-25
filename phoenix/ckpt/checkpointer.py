"""Synchronous sharded checkpointer with a two-phase commit (SPEC §3.2, week 3).

save() = snapshot -> persist -> commit, all on the training thread:
  1. snapshot: copy every local shard this rank writes to host memory.
  2. persist:  write rank{r}.bin.tmp, fsync, rename to rank{r}.bin, fsync the directory.
  3. commit:   rank 0 gathers each rank's chunk table and checksums, writes manifest.json
               atomically (tmp + fsync + rename + dir fsync), then LATEST, then retention.
A checkpoint exists only if its manifest exists. This is the baseline (ckpt.mode: sync); the
default async path (phoenix/ckpt/async_ckpt.py) subclasses it, keeping the format and load().

load() resolves the newest directory with a valid manifest by scanning, not by trusting LATEST
(a crash between the manifest rename and the LATEST update leaves LATEST one save behind).
Every rank reads and checksums its chunks before any state is touched; the ranks agree with one
all-reduce, and if any rank failed they all fall back to the previous checkpoint together.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from phoenix.ckpt import commit as cm
from phoenix.ckpt import format as fmt
from phoenix.ckpt import reshard
from phoenix.ckpt.state import (
    TensorEntry,
    assign_writers,
    model_entries,
    optim_entries,
    param_groups_json,
    rectangle,
    reseed_rng,
    restore_param_groups,
    rng_state,
    set_rng_state,
)
from phoenix.fsutil import check_disk_fault, fsync_dir

# Named points where a test can inject a crash (fault=lambda p: os._exit(1) if p == ...).
FAULT_POINTS = (
    "after_rank_tmp",  # this rank's tmp file is written and fsynced, not yet renamed
    "after_rank_file",  # this rank's file is renamed into place
    "before_manifest",  # rank 0: all ranks done, manifest not written
    "after_manifest",  # rank 0: committed, LATEST not yet updated
    "after_latest",  # rank 0: LATEST updated, retention not yet run
)


@dataclass
class SaveStats:
    step: int
    path: Path  # sync: the committed dir; async: the in-flight dir being written
    blocking_ms: float  # everything save() blocked the training loop for (sync: all of it)
    snapshot_ms: float
    persist_ms: float  # async: not known when save() returns (0.0); see AsyncCheckpointer.poll
    commit_ms: float
    bytes_written: int  # by this rank
    wait_ms: float = 0.0  # async: backpressure, waiting for the previous save to finish
    skipped: bool = False  # async, backpressure="skip": the previous save was still running
    # Why the save failed (on any rank: every rank reports the same), or None. Sync only; an
    # async failure arrives later through AsyncCheckpointer.take_finished().
    failed: str | None = None


@dataclass
class LoadResult:
    step: int
    path: Path
    state: dict[str, Any]  # the manifest's JSON state section (loader, scheduler, ...)
    skipped: list[str] = field(default_factory=list)  # reasons newer checkpoints were rejected
    load_ms: float = 0.0
    read_ms: float = 0.0  # manifests + chunk reads + checksums, rejected candidates included
    reshard_ms: float = 0.0  # planning the target rows and copying them into the local shards
    saved_world_size: int = 0
    bytes_read: int = 0  # by this rank: every chunk overlapping a target, read whole to verify
    bytes_needed: int = 0  # by this rank: the target rows alone


@dataclass
class _Snapshot:
    step: int
    entries: list[TensorEntry]
    host: list[torch.Tensor]  # host copies of the entries this rank writes, same order
    rng: dict[str, Any]  # this rank's RNG state at the snapshot, not at persist


def _default_log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Checkpointer:
    def __init__(
        self,
        root: str | Path,
        keep: int = 3,
        rank: int = 0,
        world_size: int = 1,
        fault: Callable[[str], None] | None = None,
        log: Callable[[str], None] = _default_log,
        balanced_dedup: bool = True,
    ):
        if keep < 1:
            raise ValueError("keep must be >= 1")
        self.root = Path(root)
        self.keep = keep
        self.rank = rank
        self.world_size = world_size
        self.balanced_dedup = balanced_dedup
        self._fault = fault
        self._log_fn = log

    # ------------------------------------------------------------------ collectives
    @property
    def _distributed(self) -> bool:
        return self.world_size > 1 and dist.is_available() and dist.is_initialized()

    def _barrier(self) -> None:
        if self._distributed:
            dist.barrier()

    def _gather(self, obj: Any) -> list[Any]:
        if not self._distributed:
            return [obj]
        out: list[Any] = [None] * self.world_size
        dist.all_gather_object(out, obj)
        return out

    def _broadcast(self, obj: Any) -> Any:
        if not self._distributed:
            return obj
        box = [obj]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def _all_ok(self, ok: bool) -> bool:
        if not self._distributed:
            return ok
        dev = "cuda" if dist.get_backend() == "nccl" else "cpu"
        t = torch.tensor([1 if ok else 0], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return bool(t.item())

    def _point(self, name: str) -> None:
        if self._fault is not None:
            self._fault(name)

    def _log(self, msg: str) -> None:
        self._log_fn(f"[ckpt rank{self.rank}] {msg}")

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
        snap = self.snapshot(step, model, opt)
        full_state = self.json_state(step, model, opt, sched, state)
        t1 = time.perf_counter()
        step_dir = self.root / fmt.step_dir_name(step)
        self._prepare_dir(step_dir)
        # A failed write (a full disk) must not leave the other ranks waiting in the commit's
        # gather: every rank agrees on success first, and a failed save is dropped whole.
        record: dict[str, Any] | None = None
        error = ""
        try:
            record = self.persist(snap, step_dir)
        except OSError as e:
            error = f"rank {self.rank}: {type(e).__name__}: {e}"
        if not self._all_ok(not error):
            reasons = [r for r in self._gather(error) if r]
            why = "; ".join(reasons)
            self._log(f"save of step {step} failed, checkpoint dropped: {why}")
            if self.rank == 0:
                shutil.rmtree(step_dir, ignore_errors=True)
            self._barrier()
            t3 = time.perf_counter()
            return SaveStats(
                step=step,
                path=step_dir,
                blocking_ms=(t3 - t0) * 1e3,
                snapshot_ms=(t1 - t0) * 1e3,
                persist_ms=(t3 - t1) * 1e3,
                commit_ms=0.0,
                bytes_written=0,
                failed=why,
            )
        assert record is not None
        t2 = time.perf_counter()
        self.commit(step_dir, record, full_state, config_hash)
        t3 = time.perf_counter()
        return SaveStats(
            step=step,
            path=step_dir,
            blocking_ms=(t3 - t0) * 1e3,
            snapshot_ms=(t1 - t0) * 1e3,
            persist_ms=(t2 - t1) * 1e3,
            commit_ms=(t3 - t2) * 1e3,
            bytes_written=record["nbytes"],
        )

    def entries(self, model: torch.nn.Module, opt: torch.optim.Optimizer) -> list[TensorEntry]:
        """Every tensor in the checkpoint as this rank sees it, with its writer assigned."""
        entries = model_entries(model, self.rank) + optim_entries(model, opt, self.rank)[0]
        return assign_writers(entries, self.rank, self.world_size, self.balanced_dedup)

    def json_state(
        self,
        step: int,
        model: torch.nn.Module,
        opt: torch.optim.Optimizer,
        sched: Any,
        state: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """The manifest's world-size-independent JSON state, as of now (call at the snapshot)."""
        _, extra_opt = optim_entries(model, opt, self.rank)
        return {
            "step": step,
            "optimizer": {"param_groups": param_groups_json(model, opt), "extra": extra_opt},
            "scheduler": sched.state_dict() if sched is not None else None,
            **(state or {}),
        }

    def snapshot(self, step: int, model: torch.nn.Module, opt: torch.optim.Optimizer) -> _Snapshot:
        """Copy every local shard this rank writes to host memory. After this returns the
        training loop may mutate parameters and optimizer state again."""
        entries = self.entries(model, opt)
        host = [e.local.detach().to("cpu", copy=True).contiguous() for e in entries if e.write]
        return _Snapshot(step, entries, host, rng_state())

    def _prepare_dir(self, step_dir: Path) -> None:
        """Clear a directory left at this step before anyone writes into it. An incomplete one
        (a crashed save) is deleted. A committed one (a run resumed from an older step, or past
        a corrupt checkpoint) is moved aside under a non-step name, so loaders stop seeing it,
        and deleted only after the replacement commits."""
        if self.rank == 0:
            if step_dir.exists():
                if (step_dir / fmt.MANIFEST).exists():
                    aside = self.root / f"{fmt.REPLACED_PREFIX}{step_dir.name}"
                    if aside.exists():
                        shutil.rmtree(aside)
                    self._log(f"replacing committed {step_dir.name} (moved aside until commit)")
                    os.replace(step_dir, aside)
                else:
                    self._log(f"removing incomplete {step_dir.name}")
                    shutil.rmtree(step_dir)
            self.root.mkdir(parents=True, exist_ok=True)
            step_dir.mkdir()
            fsync_dir(self.root)
        self._barrier()

    def persist(self, snap: _Snapshot, step_dir: Path) -> dict[str, Any]:
        """Write this rank's chunks to rank{r}.bin (tmp + fsync + rename). Returns the chunk
        table rank 0 needs for the manifest."""
        name = f"rank{self.rank}.bin"
        final = step_dir / name
        tmp = step_dir / (name + ".tmp")
        chunks: dict[str, dict[str, Any]] = {}
        meta: dict[str, dict[str, Any]] = {}
        offset = 0
        written = iter(snap.host)
        with open(tmp, "wb") as f:
            for e in snap.entries:
                meta[e.key] = {
                    "global_shape": e.global_shape,
                    "dtype": fmt.dtype_name(e.local.dtype),
                    "placement": e.placement,
                }
                if not e.write:
                    continue
                host = next(written)
                data = fmt.tensor_bytes(host)
                start = fmt.align_up(offset)
                check_disk_fault()
                if start > offset:
                    f.write(b"\0" * (start - offset))
                f.write(data)
                offset = start + len(data)
                chunks[e.key] = {
                    "rank": self.rank,
                    "file": name,
                    "byte_offset": start,
                    "nbytes": len(data),
                    "global_offsets": e.global_offsets,
                    "local_shape": list(host.shape),
                    "checksum": fmt.checksum(data),
                }
            f.flush()
            os.fsync(f.fileno())
        self._point("after_rank_tmp")
        os.replace(tmp, final)
        fsync_dir(step_dir)
        self._point("after_rank_file")
        return {
            "rank": self.rank,
            "file": name,
            "nbytes": offset,
            "chunks": chunks,
            "meta": meta,
            "rng": snap.rng,
        }

    def commit(
        self,
        step_dir: Path,
        record: dict[str, Any],
        state: dict[str, Any],
        config_hash: str,
    ) -> None:
        records = self._gather(record)
        if self.rank == 0:
            self._point("before_manifest")
            manifest = cm.build_manifest(records, state, config_hash, self.world_size)
            cm.write_manifest(step_dir, manifest)  # <- the commit point
            self._point("after_manifest")
            cm.update_latest(self.root, state["step"])
            self._point("after_latest")
            cm.retain(self.root, self.keep, state["step"], self._log)
        self._barrier()  # save() returns on every rank only once the checkpoint is committed

    # ------------------------------------------------------------------ load
    def candidates(self) -> list[int]:
        """Committed steps, newest first, as rank 0 sees them (all ranks get the same list)."""
        steps = fmt.committed_steps(self.root) if self.rank == 0 else None
        return list(self._broadcast(steps))

    def load(
        self,
        model: torch.nn.Module,
        opt: torch.optim.Optimizer,
        sched: Any = None,
        config_hash: str | None = None,
        step: int | None = None,
    ) -> LoadResult | None:
        """Load the newest usable checkpoint (or exactly `step`) at this world size, whatever
        world size saved it. Returns None if there is none.

        Corrupt or incomplete checkpoints are skipped with a logged reason. A checkpoint for a
        different config or model structure is an error, not a fallback: falling back would
        silently resume from older state.
        """
        t0 = time.perf_counter()
        steps = self.candidates()
        if step is not None:
            steps = [s for s in steps if s == step]
            if not steps:
                raise FileNotFoundError(f"no committed checkpoint at step {step} in {self.root}")
        skipped: list[str] = []
        read_s = 0.0
        for s in steps:
            tr = time.perf_counter()
            step_dir = self.root / fmt.step_dir_name(s)
            manifest: dict[str, Any] | None = None
            tensors: dict[str, torch.Tensor] = {}
            io = {"read": 0, "needed": 0}
            reason = ""
            # Any failure to *read* becomes a fallback reason on this rank, never an exception
            # that would leave the other ranks waiting in the all_reduce below. Compatibility
            # and target planning raise: they depend only on the manifest and the model
            # structure, which every rank shares, so every rank raises together.
            try:
                manifest = fmt.read_manifest(step_dir)
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
            if manifest is not None:
                self._check_compatible(manifest, config_hash)
                tp = time.perf_counter()
                targets = self._targets(manifest, model)
                plan_s = time.perf_counter() - tp
                tr += plan_s  # planning is reshard work, not reading
                try:
                    tensors = self._read_rank(step_dir, manifest, targets, io)
                except Exception as e:
                    reason = f"{type(e).__name__}: {e}"
            ok = self._all_ok(not reason)
            read_s += time.perf_counter() - tr
            if not ok:
                why = reason or "another rank failed to read it"
                self._log(f"skipping {step_dir.name}: {why}")
                skipped.append(f"{step_dir.name}: {why}")
                continue
            assert manifest is not None
            ta = time.perf_counter()
            self._apply(manifest, tensors, model, opt, sched)
            self._barrier()
            reshard_s = plan_s + time.perf_counter() - ta
            return LoadResult(
                step=manifest["step"],
                path=step_dir,
                state=manifest["state"],
                skipped=skipped,
                load_ms=(time.perf_counter() - t0) * 1e3,
                read_ms=read_s * 1e3,
                reshard_ms=reshard_s * 1e3,
                saved_world_size=manifest["world_size"],
                bytes_read=io["read"],
                bytes_needed=io["needed"],
            )
        if skipped:
            self._log(f"no usable checkpoint in {self.root}; skipped {len(skipped)}")
        return None

    def _check_compatible(self, m: dict[str, Any], config_hash: str | None) -> None:
        if config_hash is not None and m["config_hash"] != config_hash:
            raise ValueError(
                f"config hash {config_hash[:12]} != checkpoint {m['config_hash'][:12]}: "
                "resuming a different model/optimizer/data config"
            )
        if m["world_size"] != self.world_size and self.rank == 0:
            self._log(
                f"resharding step {m['step']}: saved at W={m['world_size']}, "
                f"loading at W={self.world_size}"
            )

    def _targets(
        self, m: dict[str, Any], model: torch.nn.Module
    ) -> dict[str, tuple[int, list[int]]]:
        """For every saved tensor, this rank's target (first global row, local shape).

        Model tensors take the live tensor's rectangle. Optimizer state with its parameter's
        global shape is sharded like the parameter (how FSDP2 + AdamW lay out exp_avg and
        exp_avg_sq); anything else (AdamW's scalar `step`) is loaded whole on every rank.
        """
        live = {e.key: e for e in model_entries(model, self.rank)}
        saved_model = {k for k in m["tensors"] if k.startswith("model/")}
        if saved_model != set(live):
            missing, extra = set(live) - saved_model, saved_model - set(live)
            raise ValueError(f"model/checkpoint mismatch: missing {missing}, unexpected {extra}")
        params = dict(model.named_parameters())
        out: dict[str, tuple[int, list[int]]] = {}
        for key, t in m["tensors"].items():
            gshape = list(t["global_shape"])
            if key.startswith("model/"):
                e = live[key]
                if gshape != e.global_shape:
                    raise ValueError(f"{key}: saved global shape {gshape} != live {e.global_shape}")
                if t["dtype"] != fmt.dtype_name(e.local.dtype):
                    raise ValueError(f"{key}: saved dtype {t['dtype']} != live {e.local.dtype}")
                out[key] = (e.global_offsets[0] if gshape else 0, list(e.local.shape))
                continue
            if not key.startswith("optim/"):
                raise ValueError(f"unknown checkpoint key {key}")
            name = key[len("optim/") :].rsplit("/", 1)[0]
            if name not in params:
                raise ValueError(f"checkpoint optimizer state for unknown parameter {name}")
            p = params[name]
            if gshape and gshape == list(p.shape):
                local, _, offs, _ = rectangle(p, self.rank)
                out[key] = (offs[0], list(local.shape))
            else:
                out[key] = (0, gshape)
        return out

    def _read_rank(
        self,
        step_dir: Path,
        m: dict[str, Any],
        targets: dict[str, tuple[int, list[int]]],
        io: dict[str, int],
    ) -> dict[str, torch.Tensor]:
        """Fill every target from the saved chunks that overlap it. Each overlapping chunk is
        read whole and checksummed before any of its rows are used. Touches no live state."""
        out: dict[str, torch.Tensor] = {}
        fds: dict[str, int] = {}

        def read_chunk(c: dict[str, Any], key: str) -> bytes:
            name = c["file"]
            if name not in fds:
                try:
                    fds[name] = os.open(step_dir / name, os.O_RDONLY)
                except FileNotFoundError:
                    raise fmt.CheckpointError(f"{step_dir.name}/{name} missing") from None
            data = os.pread(fds[name], c["nbytes"], c["byte_offset"])
            if len(data) != c["nbytes"]:
                raise fmt.CheckpointError(f"{step_dir.name}/{name}: short read at {key}")
            if fmt.checksum(data) != c["checksum"]:
                raise fmt.CheckpointError(f"{step_dir.name}/{name}: checksum mismatch at {key}")
            io["read"] += len(data)
            return data

        try:
            for key, t in m["tensors"].items():
                dtype = fmt.dtype_from_name(t["dtype"])
                start, shape = targets[key]
                chunks = reshard.sorted_chunks(key, t)
                if not t["global_shape"]:
                    out[key] = fmt.tensor_from_bytes(read_chunk(chunks[0], key), dtype, [])
                    io["needed"] += dtype.itemsize
                    continue
                dst = torch.empty(shape, dtype=dtype)
                rb = reshard.row_bytes(t)
                io["needed"] += shape[0] * rb
                for op in reshard.plan(chunks, start, shape[0]):
                    c = chunks[op.chunk]
                    src = fmt.tensor_from_bytes(read_chunk(c, key), dtype, c["local_shape"])
                    dst[op.dst_row : op.dst_row + op.rows] = src[op.src_row : op.src_row + op.rows]
                out[key] = dst
        finally:
            for fd in fds.values():
                os.close(fd)
        return out

    @torch.no_grad()
    def _apply(
        self,
        m: dict[str, Any],
        tensors: dict[str, torch.Tensor],
        model: torch.nn.Module,
        opt: torch.optim.Optimizer,
        sched: Any,
    ) -> None:
        """Copy verified tensors into live state. Everything that could fail on one rank only
        was checked before the ranks agreed to load."""
        params = dict(model.named_parameters())
        for e in model_entries(model, self.rank):
            e.local.copy_(tensors[e.key].to(e.local.device))

        # Optimizer state is rebuilt from the checkpoint, never merged into what was there.
        opt.state.clear()
        for key, t in m["tensors"].items():
            if not key.startswith("optim/"):
                continue
            name, skey = key[len("optim/") :].rsplit("/", 1)
            p = params[name]
            src = tensors[key]
            if t["global_shape"] and list(t["global_shape"]) == list(p.shape):
                # Same layout as the parameter: a DTensor with its sharding at this W.
                live = torch.zeros_like(p, dtype=src.dtype)
                local = live.to_local() if isinstance(live, DTensor) else live
                local.copy_(src.to(local.device))
            else:
                # Replicated state (AdamW's scalar `step`) stays where the optimizer keeps it:
                # on CPU unless capturable/fused, which we do not use.
                live = src.clone()
            opt.state[p][skey] = live
        for name, kv in m["state"]["optimizer"].get("extra", {}).items():
            opt.state[params[name]].update(kv)
        restore_param_groups(model, opt, m["state"]["optimizer"]["param_groups"])
        if sched is not None and m["state"].get("scheduler") is not None:
            sched.load_state_dict(m["state"]["scheduler"])
        if m["world_size"] == self.world_size:
            (mine,) = [r for r in m["ranks"] if r["rank"] == self.rank]
            set_rng_state(mine["rng"])
        else:
            seed = int(m["state"].get("config", {}).get("train", {}).get("seed", 0))
            reseed_rng(seed, m["step"], self.rank)
            if self.rank == 0:
                self._log(
                    f"RNG reseeded from (seed={seed}, step={m['step']}, rank): per-rank "
                    f"streams do not map from W={m['world_size']} to W={self.world_size}"
                )
