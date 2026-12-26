"""PyTorch DCP as a drop-in checkpointer: the baseline for E1 and E4 (week 7).

ckpt.mode "dcp" calls torch.distributed.checkpoint.save; "dcp_async" and "dcp_async_proc" call
async_save with the thread- or process-based checkpointer. The model and optimizer go through
DCP's own planner, storage writer and resharding (get_state_dict / set_state_dict), untouched.
What phoenix adds around it is only what a resumable training run needs and DCP does not
store: the loader position, scheduler, step, per-rank RNG and config hash, in a manifest.json
that rank 0 writes after DCP has finished, then the same atomic directory rename as phoenix
(phoenix.ckpt.commit.publish). So a crash mid-save never leaves a step_X that resume would pick,
and the supervisor's "newest step with a manifest" rule works unchanged.

Not a phoenix format: phoenix's Checkpointer cannot read these directories, nor this class
phoenix's. A run uses one mode throughout.
"""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType

from phoenix.ckpt import commit as cm
from phoenix.ckpt import format as fmt
from phoenix.ckpt.checkpointer import Checkpointer, LoadResult, SaveStats
from phoenix.ckpt.state import reseed_rng, rng_state, set_rng_state
from phoenix.fsutil import atomic_write_bytes

FORMAT = "phoenix-dcp"
MODES = {"dcp": None, "dcp_async": "thread", "dcp_async_proc": "process"}


def dir_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


class DcpCheckpointer(Checkpointer):
    """Same save/load/poll surface as phoenix's checkpointers; see the module docstring.

    Async modes allow one save in flight (backpressure "block", like phoenix's default): a
    save waits for the previous one. A finished async save is committed by rank 0 in poll().
    """

    def __init__(
        self,
        root: str | Path,
        keep: int = 3,
        rank: int = 0,
        world_size: int = 1,
        mode: str = "dcp",
        **kw: Any,
    ):
        super().__init__(root, keep, rank, world_size, **kw)
        if mode not in MODES:
            raise ValueError(f"DCP mode must be one of {sorted(MODES)}, got {mode!r}")
        self.mode = mode
        self.async_type = MODES[mode]
        self.run_id: str = self._broadcast(uuid.uuid4().hex[:8])
        self._seq = 0
        # DCP's thread-based async save runs collectives from a background thread; on the
        # training process group they would interleave with training's. A separate gloo group
        # (state is staged to CPU first) is what the DCP docs recommend.
        self._pg: Any = None
        if self.async_type is not None and self._distributed:
            self._pg = dist.new_group(backend="gloo")
        self._inflight: dict[str, Any] | None = None
        self.finished: list[dict[str, Any]] = []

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
        if self._inflight is not None:
            self.wait()
        t_wait = time.perf_counter()
        msd, osd = get_state_dict(model, opt)
        sd = {"model": msd, "optim": osd}
        rngs = self._gather(rng_state())
        coord = {
            "format": FORMAT,
            "version": 1,
            "dcp_mode": self.mode,
            "step": step,
            "world_size": self.world_size,
            "config_hash": config_hash,
            "state": {
                "step": step,
                "scheduler": sched.state_dict() if sched is not None else None,
                **(state or {}),
            },
            "rng": rngs,
        }
        self._seq += 1
        d = self.root / cm.inflight_name(self.run_id, self._seq, step)
        if self.rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
        unix0 = time.time()
        if self.async_type is None:
            dcp.save(sd, checkpoint_id=str(d))
            t1 = time.perf_counter()
            self._commit(d, coord)
            t2 = time.perf_counter()
            return SaveStats(
                step,
                self.root / fmt.step_dir_name(step),
                blocking_ms=(t2 - t0) * 1e3,
                snapshot_ms=0.0,
                persist_ms=(t1 - t_wait) * 1e3,
                commit_ms=(t2 - t1) * 1e3,
                bytes_written=0,
                wait_ms=(t_wait - t0) * 1e3,
            )
        res = dcp.async_save(
            sd,
            checkpoint_id=str(d),
            process_group=self._pg,
            async_checkpointer_type=AsyncCheckpointerType(self.async_type),
        )
        fut: Future = res if isinstance(res, Future) else res.upload_completion
        inf: dict[str, Any] = {"fut": fut, "dir": d, "coord": coord, "unix": unix0, "step": step}
        # When DCP finished, not when poll() noticed: poll runs between training steps, and
        # time-to-durable must not be rounded up to a step (phoenix's writer timestamps its
        # commit the same way).
        fut.add_done_callback(lambda _f: inf.setdefault("done_unix", time.time()))
        self._inflight = inf
        t1 = time.perf_counter()
        return SaveStats(
            step,
            d,
            blocking_ms=(t1 - t0) * 1e3,
            snapshot_ms=(t1 - t_wait) * 1e3,
            persist_ms=0.0,
            commit_ms=0.0,
            bytes_written=0,
            wait_ms=(t_wait - t0) * 1e3,
        )

    def _commit(self, d: Path, coord: dict[str, Any]) -> None:
        """After DCP's save returned on every rank (its finish step gathered every rank's
        write results, so rank 0's .metadata is written last): manifest, rename, retain."""
        if self.rank == 0:
            atomic_write_bytes(d / fmt.MANIFEST, json.dumps(coord).encode())
            cm.publish(self.root, d, coord["step"], self._log, self._point)
            cm.update_latest(self.root, coord["step"])
            cm.retain(self.root, self.keep, coord["step"], self._log)
        if self.async_type is None:
            self._barrier()

    # ------------------------------------------------------------------ async progress
    def _finish(self, block: bool) -> None:
        inf = self._inflight
        if inf is None or (not block and not inf["fut"].done()):
            return
        status, err, commit_s = "committed", "", 0.0
        try:
            inf["fut"].result()
            # Rank 0's future completes after DCP's finish step, which waits for every rank's
            # writes; other ranks' futures may complete earlier. Only rank 0 commits.
            tc = time.perf_counter()
            self._commit(inf["dir"], inf["coord"])
            commit_s = time.perf_counter() - tc
        except Exception as e:  # a failed save is dropped, training goes on
            status, err = "failed", f"{type(e).__name__}: {e}"
            self._log(f"DCP async save of step {inf['step']} failed: {err}")
        res = {
            "op": "done",
            "step": inf["step"],
            "status": status if self.rank == 0 else "written",
            "durable_ms": (inf.get("done_unix", time.time()) + commit_s - inf["unix"]) * 1e3,
        }
        if err:
            res["error"] = err
        self.finished.append(res)
        self._inflight = None

    def poll(self) -> None:
        self._finish(block=False)

    def wait(self, timeout: float | None = None) -> dict[str, Any] | None:
        if self._inflight is None:
            return None
        self._finish(block=True)
        return self.finished[-1] if self.finished else None

    def take_finished(self) -> list[dict[str, Any]]:
        out, self.finished = self.finished, []
        return out

    @property
    def in_flight(self) -> bool:
        return self._inflight is not None

    def close(self) -> None:
        self.wait()
        if self.async_type == "process":
            # DCP keeps one checkpoint process per trainer for the process's lifetime and stops
            # it only from a finalizer, which os._exit (exit_process) never runs: stop it here.
            with contextlib.suppress(Exception):
                from torch.distributed.checkpoint import _async_process_executor as ape

                proc = ape._CHECKPOINT_PROCESS
                ape._CHECKPOINT_PROCESS = None
                if proc is not None:
                    proc.__del__()

    # ------------------------------------------------------------------ load
    def load(
        self,
        model: torch.nn.Module,
        opt: torch.optim.Optimizer,
        sched: Any = None,
        config_hash: str | None = None,
        step: int | None = None,
    ) -> LoadResult | None:
        self.wait()
        t0 = time.perf_counter()
        steps = self.candidates()
        if step is not None:
            steps = [s for s in steps if s == step]
            if not steps:
                raise FileNotFoundError(f"no committed checkpoint at step {step} in {self.root}")
        skipped: list[str] = []
        for s in steps:
            d = self.root / fmt.step_dir_name(s)
            m: dict[str, Any] | None = None
            reason = ""
            try:
                m = json.loads((d / fmt.MANIFEST).read_text())
                if m.get("format") != FORMAT:
                    reason = f"not a {FORMAT} manifest"
            except (OSError, ValueError) as e:
                reason = f"{type(e).__name__}: {e}"
            if not self._all_ok(not reason):
                skipped.append(f"{d.name}: {reason or 'another rank failed to read it'}")
                continue
            assert m is not None
            if config_hash is not None and m["config_hash"] != config_hash:
                raise ValueError(
                    f"config hash {config_hash[:12]} != checkpoint {m['config_hash'][:12]}"
                )
            msd, osd = get_state_dict(model, opt)
            sd: dict[str, Any] = {"model": msd, "optim": osd}
            try:
                dcp.load(sd, checkpoint_id=str(d))  # raises on every rank together
            except Exception as e:
                skipped.append(f"{d.name}: {type(e).__name__}: {e}")
                self._log(f"skipping {d.name}: {e}")
                continue
            set_state_dict(model, opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
            if sched is not None and m["state"].get("scheduler") is not None:
                sched.load_state_dict(m["state"]["scheduler"])
            if m["world_size"] == self.world_size:
                set_rng_state(m["rng"][self.rank])
            else:
                seed = int(m["state"].get("config", {}).get("train", {}).get("seed", 0))
                reseed_rng(seed, m["step"], self.rank)
            self._barrier()
            ms = (time.perf_counter() - t0) * 1e3
            return LoadResult(
                step=m["step"],
                path=d,
                state=m["state"],
                skipped=skipped,
                load_ms=ms,
                read_ms=ms,  # DCP reads and reshards in one call
                reshard_ms=0.0,
                saved_world_size=m["world_size"],
            )
        return None
