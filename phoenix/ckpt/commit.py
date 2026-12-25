"""Manifest building, publishing and retention. Standard library + xxhash only: the async path
runs this inside rank 0's writer process, which never imports torch.

Two ways a checkpoint becomes visible, both ending with a `step_XXXXXXXX/manifest.json` that a
loader trusts:

- sync (week 3): ranks write into `step_X/` itself; the atomic manifest write is the commit point.
- async (week 5): ranks write into `.inflight-<run>-<seq>-step_X/`, a name loaders never look at.
  Rank 0's writer writes the manifest there, then renames the directory to `step_X`. The rename
  is the commit point. No rank ever writes into a directory a loader can see, so there is no
  directory-preparation barrier before a save.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from phoenix.ckpt import format as fmt
from phoenix.fsutil import atomic_write_bytes, fsync_dir

SHARD0 = "shard0"  # same strings as phoenix.ckpt.state (which imports torch)
REPLICATE = "replicate"
INFLIGHT_PREFIX = ".inflight-"

Log = Callable[[str], None]


def inflight_name(run_id: str, seq: int, step: int) -> str:
    return f"{INFLIGHT_PREFIX}{run_id}-{seq:08d}-{fmt.step_dir_name(step)}"


def parse_inflight(name: str) -> tuple[str, int] | None:
    """(run_id, seq) of an in-flight directory name, else None."""
    if not name.startswith(INFLIGHT_PREFIX):
        return None
    parts = name[len(INFLIGHT_PREFIX) :].split("-")
    if len(parts) < 3 or not parts[1].isdigit():
        return None
    return parts[0], int(parts[1])


def build_manifest(
    records: list[dict[str, Any]],
    state: dict[str, Any],
    config_hash: str,
    world_size: int,
) -> dict[str, Any]:
    """Merge every rank's record ({rank, file, nbytes, chunks, meta, rng}) into a manifest.
    Raises RuntimeError if the records do not tile every tensor exactly."""
    if sorted(r["rank"] for r in records) != list(range(world_size)):
        raise RuntimeError(f"records from ranks {[r['rank'] for r in records]}, W={world_size}")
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
            if len(t["chunks"]) != world_size or rows != t["global_shape"][0]:
                raise RuntimeError(f"{key}: chunks cover {rows} of {t['global_shape']} rows")
        elif len(t["chunks"]) != 1:
            raise RuntimeError(f"{key}: replicated tensor has {len(t['chunks'])} chunks")
    return {
        "format": fmt.FORMAT,
        "version": fmt.VERSION,
        "step": state["step"],
        "world_size": world_size,
        "mesh": {"shape": [world_size], "dims": ["dp_shard"]},
        "config_hash": config_hash,
        "created_unix": time.time(),
        "tensors": tensors,
        "ranks": [
            {"rank": r["rank"], "file": r["file"], "nbytes": r["nbytes"], "rng": r["rng"]}
            for r in sorted(records, key=lambda r: r["rank"])
        ],
        "state": state,
    }


def write_manifest(step_dir: Path, manifest: dict[str, Any]) -> None:
    blob = json.dumps(manifest, sort_keys=True, indent=1).encode()
    atomic_write_bytes(step_dir / fmt.MANIFEST, blob)


def publish(root: Path, inflight: Path, step: int, log: Log, point: Log) -> Path:
    """Make a fully written in-flight directory (manifest included) the committed `step_X`.

    A committed `step_X` already there (a run resumed from an older step, or past a corrupt
    checkpoint) is moved aside first and deleted by retention after the rename; an incomplete
    one is deleted. Between the move and the rename no `step_X` exists, so a crash there loses
    that old step, never exposes a partial one."""
    final = root / fmt.step_dir_name(step)
    if final.exists():
        if (final / fmt.MANIFEST).exists():
            aside = root / f"{fmt.REPLACED_PREFIX}{final.name}"
            if aside.exists():
                shutil.rmtree(aside)
            log(f"replacing committed {final.name} (moved aside until commit)")
            os.replace(final, aside)
        else:
            log(f"removing incomplete {final.name}")
            shutil.rmtree(final)
    point("before_rename")
    os.replace(inflight, final)  # <- the commit point
    fsync_dir(root)
    point("after_rename")
    return final


def update_latest(root: Path, step: int) -> None:
    atomic_write_bytes(root / fmt.LATEST, (fmt.step_dir_name(step) + "\n").encode())


def retain(
    root: Path,
    keep: int,
    just: int,
    log: Log,
    inflight_live: Callable[[str, int], bool] = lambda run, seq: False,
) -> None:
    """Runs after `just` committed; never deletes it. Keeps `just` and the newest keep-1
    committed checkpoints older than it. Removes, with a log line:
      - step dirs newer than `just`: an abandoned timeline (resume from an older step, or
        --resume none into a used root); left alone, a later auto-resume would pick them;
      - incomplete step dirs (crash leftovers) and committed dirs moved aside by a re-save;
      - in-flight dirs for which inflight_live(run_id, seq) is False (other runs' leftovers,
        and this run's abandoned saves). Other ranks may already be writing the next save's
        in-flight dir, so the caller must keep those.
    """
    older_kept = 0
    for d in sorted(root.iterdir(), key=lambda p: fmt.parse_step(p.name) or -1)[::-1]:
        if d.name.startswith(fmt.REPLACED_PREFIX):
            shutil.rmtree(d, ignore_errors=True)
            continue
        fl = parse_inflight(d.name)
        if fl is not None:
            if not inflight_live(*fl):
                log(f"removing abandoned {d.name}")
                shutil.rmtree(d, ignore_errors=True)
            continue
        s = fmt.parse_step(d.name)
        if s is None or s == just or not d.is_dir():
            continue
        committed = (d / fmt.MANIFEST).exists()
        if s > just:
            log(f"removing {d.name}: newer than {fmt.step_dir_name(just)} just saved")
        elif not committed:
            log(f"removing incomplete {d.name}")
        elif older_kept < keep - 1:
            older_kept += 1
            continue
        shutil.rmtree(d, ignore_errors=True)
    fsync_dir(root)
