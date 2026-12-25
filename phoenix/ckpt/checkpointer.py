"""Synchronous sharded checkpointer with a two-phase commit (SPEC §3.2, week 3).

save() = snapshot -> persist -> commit, all on the training thread:
  1. snapshot: copy every local shard this rank writes to host memory.
  2. persist:  write rank{r}.bin.tmp, fsync, rename to rank{r}.bin, fsync the directory.
  3. commit:   rank 0 gathers each rank's chunk table and checksums, writes manifest.json
               atomically (tmp + fsync + rename + dir fsync), then LATEST, then retention.
A checkpoint exists only if its manifest exists. snapshot and persist are separate functions so
week 5 can move persist into a writer process without changing the format or the commit.

load() resolves the newest directory with a valid manifest by scanning, not by trusting LATEST
(a crash between the manifest rename and the LATEST update leaves LATEST one save behind).
Every rank reads and checksums its chunks before any state is touched; the ranks agree with one
all-reduce, and if any rank failed they all fall back to the previous checkpoint together.
"""

from __future__ import annotations

import json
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

from phoenix.ckpt import format as fmt
from phoenix.ckpt.state import (
    REPLICATE,
    SHARD0,
    TensorEntry,
    model_entries,
    optim_entries,
    param_fqns,
    param_groups_json,
    restore_param_groups,
    rng_state,
    set_rng_state,
)
from phoenix.data.shards import atomic_write_bytes, fsync_dir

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
    path: Path
    blocking_ms: float  # everything save() blocked the training loop for (sync: all of it)
    snapshot_ms: float
    persist_ms: float
    commit_ms: float
    bytes_written: int  # by this rank


@dataclass
class LoadResult:
    step: int
    path: Path
    state: dict[str, Any]  # the manifest's JSON state section (loader, scheduler, ...)
    skipped: list[str] = field(default_factory=list)  # reasons newer checkpoints were rejected
    load_ms: float = 0.0


@dataclass
class _Snapshot:
    step: int
    entries: list[TensorEntry]
    host: list[torch.Tensor]  # host copies of the entries this rank writes, same order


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
    ):
        if keep < 1:
            raise ValueError("keep must be >= 1")
        self.root = Path(root)
        self.keep = keep
        self.rank = rank
        self.world_size = world_size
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
        t1 = time.perf_counter()
        step_dir = self.root / fmt.step_dir_name(step)
        self._prepare_dir(step_dir)
        record = self.persist(snap, step_dir)
        t2 = time.perf_counter()
        _, extra_opt = optim_entries(model, opt, self.rank)
        full_state = {
            "step": step,
            "optimizer": {"param_groups": param_groups_json(model, opt), "extra": extra_opt},
            "scheduler": sched.state_dict() if sched is not None else None,
            **(state or {}),
        }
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

    def snapshot(self, step: int, model: torch.nn.Module, opt: torch.optim.Optimizer) -> _Snapshot:
        """Copy every local shard this rank writes to host memory. After this returns the
        training loop may mutate parameters and optimizer state again."""
        entries = model_entries(model, self.rank)
        opt_entries, _ = optim_entries(model, opt, self.rank)
        entries += opt_entries
        host = [e.local.detach().to("cpu", copy=True).contiguous() for e in entries if e.write]
        return _Snapshot(step, entries, host)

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
            "rng": rng_state(),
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
            manifest = self._build_manifest(step_dir, records, state, config_hash)
            blob = json.dumps(manifest, sort_keys=True, indent=1).encode()
            atomic_write_bytes(step_dir / fmt.MANIFEST, blob)  # <- the commit point
            self._point("after_manifest")
            atomic_write_bytes(self.root / fmt.LATEST, (step_dir.name + "\n").encode())
            self._point("after_latest")
            self._retain(state["step"])
        self._barrier()  # save() returns on every rank only once the checkpoint is committed

    def _build_manifest(
        self,
        step_dir: Path,
        records: list[dict[str, Any]],
        state: dict[str, Any],
        config_hash: str,
    ) -> dict[str, Any]:
        tensors: dict[str, dict[str, Any]] = {}
        for rec in records:
            for key, m in rec["meta"].items():
                t = tensors.setdefault(key, {**m, "chunks": []})
                if t["global_shape"] != m["global_shape"] or t["dtype"] != m["dtype"]:
                    raise RuntimeError(f"ranks disagree about {key}: {t} vs {m}")
                if key in rec["chunks"]:
                    t["chunks"].append(rec["chunks"][key])
        for key, t in tensors.items():
            if t["placement"] == SHARD0:
                rows = sum(c["local_shape"][0] for c in t["chunks"])
                if len(t["chunks"]) != self.world_size or rows != t["global_shape"][0]:
                    raise RuntimeError(f"{key}: chunks cover {rows} of {t['global_shape']} rows")
            elif len(t["chunks"]) != 1:
                raise RuntimeError(f"{key}: replicated tensor has {len(t['chunks'])} chunks")
        return {
            "format": fmt.FORMAT,
            "version": fmt.VERSION,
            "step": state["step"],
            "world_size": self.world_size,
            "mesh": {"shape": [self.world_size], "dims": ["dp_shard"]},
            "config_hash": config_hash,
            "created_unix": time.time(),
            "tensors": tensors,
            "ranks": [
                {"rank": r["rank"], "file": r["file"], "nbytes": r["nbytes"], "rng": r["rng"]}
                for r in records
            ],
            "state": state,
        }

    def _retain(self, just: int) -> None:
        """Runs after `just` committed; never deletes it. Keeps `just` and the newest keep-1
        committed checkpoints older than it. Removes, with a log line:
          - step dirs newer than `just`: an abandoned timeline (resume from an older step, or
            --resume none into a used root); left alone, a later auto-resume would pick them;
          - incomplete step dirs (crash leftovers) and committed dirs moved aside by a re-save.
        """
        older_kept = 0
        for d in sorted(self.root.iterdir(), key=lambda p: fmt.parse_step(p.name) or -1)[::-1]:
            s = fmt.parse_step(d.name)
            if d.name.startswith(fmt.REPLACED_PREFIX):
                shutil.rmtree(d, ignore_errors=True)
                continue
            if s is None or s == just or not d.is_dir():
                continue
            committed = (d / fmt.MANIFEST).exists()
            if s > just:
                self._log(f"removing {d.name}: newer than {fmt.step_dir_name(just)} just saved")
            elif not committed:
                self._log(f"removing incomplete {d.name}")
            elif older_kept < self.keep - 1:
                older_kept += 1
                continue
            shutil.rmtree(d, ignore_errors=True)
        fsync_dir(self.root)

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
        """Load the newest usable checkpoint (or exactly `step`). Returns None if there is none.

        Corrupt or incomplete checkpoints are skipped with a logged reason. A checkpoint from a
        different world size or config is an error, not a fallback: falling back would silently
        resume from older state.
        """
        t0 = time.perf_counter()
        steps = self.candidates()
        if step is not None:
            steps = [s for s in steps if s == step]
            if not steps:
                raise FileNotFoundError(f"no committed checkpoint at step {step} in {self.root}")
        skipped: list[str] = []
        for s in steps:
            step_dir = self.root / fmt.step_dir_name(s)
            manifest: dict[str, Any] | None = None
            tensors: dict[str, torch.Tensor] = {}
            reason = ""
            # Any failure to read becomes a fallback reason on this rank, never an exception
            # that would leave the other ranks waiting in the all_reduce below. Only the
            # compatibility check raises: it depends on the manifest alone, so every rank
            # raises together.
            try:
                manifest = fmt.read_manifest(step_dir)
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
            if manifest is not None:
                self._check_compatible(manifest, config_hash)
                try:
                    tensors = self._read_rank(step_dir, manifest)
                except Exception as e:
                    reason = f"{type(e).__name__}: {e}"
            if not self._all_ok(not reason):
                why = reason or "another rank failed to read it"
                self._log(f"skipping {step_dir.name}: {why}")
                skipped.append(f"{step_dir.name}: {why}")
                continue
            assert manifest is not None
            self._apply(manifest, tensors, model, opt, sched)
            self._barrier()
            return LoadResult(
                step=manifest["step"],
                path=step_dir,
                state=manifest["state"],
                skipped=skipped,
                load_ms=(time.perf_counter() - t0) * 1e3,
            )
        if skipped:
            self._log(f"no usable checkpoint in {self.root}; skipped {len(skipped)}")
        return None

    def _check_compatible(self, m: dict[str, Any], config_hash: str | None) -> None:
        if m["world_size"] != self.world_size:
            raise ValueError(
                f"checkpoint was saved at world size {m['world_size']}, running at "
                f"{self.world_size}: resharding on load lands in week 4"
            )
        if config_hash is not None and m["config_hash"] != config_hash:
            raise ValueError(
                f"config hash {config_hash[:12]} != checkpoint {m['config_hash'][:12]}: "
                "resuming a different model/optimizer/data config"
            )

    def _read_rank(self, step_dir: Path, m: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Read and verify every chunk this rank needs. Touches no live state."""
        out: dict[str, torch.Tensor] = {}
        handles: dict[str, Any] = {}
        try:
            for key, t in m["tensors"].items():
                if t["placement"] == SHARD0:
                    mine = [c for c in t["chunks"] if c["rank"] == self.rank]
                elif t["placement"] == REPLICATE:
                    mine = t["chunks"]
                else:
                    raise fmt.CheckpointError(f"{key}: unknown placement {t['placement']}")
                if len(mine) != 1:
                    raise fmt.CheckpointError(f"{key}: no chunk for rank {self.rank}")
                c = mine[0]
                if c["file"] not in handles:
                    try:
                        handles[c["file"]] = open(step_dir / c["file"], "rb")  # noqa: SIM115
                    except FileNotFoundError:
                        raise fmt.CheckpointError(f"{step_dir.name}/{c['file']} missing") from None
                f = handles[c["file"]]
                f.seek(c["byte_offset"])
                data = f.read(c["nbytes"])
                if len(data) != c["nbytes"]:
                    raise fmt.CheckpointError(f"{step_dir.name}/{c['file']}: short read at {key}")
                if fmt.checksum(data) != c["checksum"]:
                    raise fmt.CheckpointError(
                        f"{step_dir.name}/{c['file']}: checksum mismatch at {key}"
                    )
                out[key] = fmt.tensor_from_bytes(
                    data, fmt.dtype_from_name(t["dtype"]), c["local_shape"]
                )
        finally:
            for f in handles.values():
                f.close()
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
        params = dict(model.named_parameters())
        live_model = {e.key: e for e in model_entries(model, self.rank)}
        saved_model = {k for k in m["tensors"] if k.startswith("model/")}
        if saved_model != set(live_model):
            missing, extra = set(live_model) - saved_model, saved_model - set(live_model)
            raise ValueError(f"model/checkpoint mismatch: missing {missing}, unexpected {extra}")
        for key, e in live_model.items():
            src = tensors[key]
            if list(src.shape) != list(e.local.shape):
                raise ValueError(f"{key}: checkpoint shard {list(src.shape)} != {e.local.shape}")
            e.local.copy_(src.to(e.local.device))

        # Optimizer state is rebuilt from the checkpoint, never merged into what was there.
        opt.state.clear()
        for key, t in m["tensors"].items():
            if not key.startswith("optim/"):
                continue
            name, skey = key[len("optim/") :].rsplit("/", 1)
            if name not in params:
                raise ValueError(f"checkpoint optimizer state for unknown parameter {name}")
            p = params[name]
            src = tensors[key]
            dtype = fmt.dtype_from_name(t["dtype"])
            if t["placement"] == SHARD0:
                if list(t["global_shape"]) != list(p.shape):
                    raise ValueError(f"{key}: global shape {t['global_shape']} != {list(p.shape)}")
                live = torch.zeros_like(p, dtype=dtype)  # same DTensor sharding as the param
                local = live.to_local() if hasattr(live, "to_local") else live
                local.copy_(src.to(local.device))
            else:
                # Replicated state (AdamW's scalar `step`) stays where the optimizer keeps it:
                # on CPU unless capturable/fused, which we do not use.
                live = src.clone()
            opt.state[p][skey] = live
        fqn_to_p = {fqn: params[fqn] for fqn in param_fqns(model).values()}
        for name, kv in m["state"]["optimizer"].get("extra", {}).items():
            opt.state[fqn_to_p[name]].update(kv)
        restore_param_groups(model, opt, m["state"]["optimizer"]["param_groups"])
        if sched is not None and m["state"].get("scheduler") is not None:
            sched.load_state_dict(m["state"]["scheduler"])
        (mine,) = [r for r in m["ranks"] if r["rank"] == self.rank]
        set_rng_state(mine["rng"])
