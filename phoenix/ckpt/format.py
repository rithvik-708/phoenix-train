"""On-disk checkpoint format (version 1).

    <root>/
      LATEST                    -> "step_00000100" (a hint for humans and tools)
      step_00000100/
        rank0.bin ... rank{W-1}.bin
        manifest.json           <- the checkpoint exists iff this exists
        rank{r}.json            (async saves only: each rank's record, already in the manifest)
      .inflight-<run>-<seq>-step_00000200/   an async save being written; never loaded
      .replaced-step_00000100/  a committed step being re-saved; removed after the new commit

A rank file is its chunks concatenated, each starting at a 4 KiB-aligned offset so a loader can
mmap or O_DIRECT-read any chunk. Every chunk is a rectangle of a global tensor:
`global_offsets` + `local_shape`, which is what lets a checkpoint load at any world size
(phoenix/ckpt/reshard.py). Loaders only look at `step_*` directories; how one comes to exist
(sync: manifest written last; async: directory renamed into place) is in phoenix/ckpt/commit.py.

Manifest (JSON, sorted keys):
    format, version, step, world_size, mesh, config_hash, created_unix
    tensors: {key: {global_shape, dtype, placement, chunks: [
        {rank, file, byte_offset, nbytes, global_offsets, local_shape, checksum}]}}
    ranks:   [{rank, file, nbytes, rng}]          per-rank RNG state (JSON, no pickle)
    state:   {step, optimizer, scheduler, loader, ...}   world-size-independent JSON state
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import xxhash

if TYPE_CHECKING:
    import torch

# torch is imported lazily: the writer process uses this module and never loads torch.

FORMAT = "phoenix-ckpt"
VERSION = 1
ALIGN = 4096
MANIFEST = "manifest.json"
LATEST = "LATEST"
STEP_PREFIX = "step_"
REPLACED_PREFIX = ".replaced-"  # a committed dir being re-saved, deleted after the new commit


@cache
def _dtypes() -> dict[str, torch.dtype]:
    import torch

    return {
        str(d).removeprefix("torch."): d
        for d in (
            torch.float32,
            torch.float64,
            torch.float16,
            torch.bfloat16,
            torch.int64,
            torch.int32,
            torch.int16,
            torch.int8,
            torch.uint8,
            torch.bool,
        )
    }


class CheckpointError(RuntimeError):
    """A checkpoint that cannot be used: missing, incomplete or corrupt. Loaders fall back."""


def dtype_name(d: torch.dtype) -> str:
    name = str(d).removeprefix("torch.")
    if name not in _dtypes():
        raise TypeError(f"unsupported checkpoint dtype {d}")
    return name


def dtype_from_name(name: str) -> torch.dtype:
    try:
        return _dtypes()[name]
    except KeyError:
        raise CheckpointError(f"unknown dtype {name!r} in manifest") from None


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def tensor_bytes(t: torch.Tensor) -> memoryview:
    """Raw bytes of a contiguous CPU tensor, for any dtype (bf16 has no numpy dtype)."""
    import torch

    t = t.detach().contiguous().reshape(-1)
    return memoryview(t.view(torch.uint8).numpy())  # type: ignore[arg-type]


def tensor_from_bytes(buf: bytes | bytearray, dtype: torch.dtype, shape: list[int]) -> torch.Tensor:
    import torch

    if len(buf) == 0:
        return torch.empty(shape, dtype=dtype)
    raw = torch.frombuffer(bytearray(buf), dtype=torch.uint8)
    return raw.view(dtype).reshape(shape)


def checksum(data: bytes | memoryview) -> str:
    return xxhash.xxh64(data).hexdigest()


def step_dir_name(step: int) -> str:
    return f"{STEP_PREFIX}{step:08d}"


def parse_step(name: str) -> int | None:
    if not name.startswith(STEP_PREFIX):
        return None
    tail = name[len(STEP_PREFIX) :]
    return int(tail) if tail.isdigit() else None


def read_manifest(step_dir: Path) -> dict[str, Any]:
    """Parse and sanity-check a manifest. Raises CheckpointError if absent or invalid."""
    path = step_dir / MANIFEST
    try:
        m = json.loads(path.read_text())
    except FileNotFoundError:
        raise CheckpointError(f"{step_dir.name}: no manifest (incomplete save)") from None
    except (OSError, ValueError) as e:
        raise CheckpointError(f"{step_dir.name}: unreadable manifest: {e}") from None
    if not isinstance(m, dict) or m.get("format") != FORMAT:
        raise CheckpointError(f"{step_dir.name}: not a {FORMAT} manifest")
    if m.get("version") != VERSION:
        raise CheckpointError(f"{step_dir.name}: format version {m.get('version')} != {VERSION}")
    for key in ("step", "world_size", "tensors", "ranks", "state", "config_hash"):
        if key not in m:
            raise CheckpointError(f"{step_dir.name}: manifest missing {key!r}")
    if parse_step(step_dir.name) != m["step"]:
        raise CheckpointError(f"{step_dir.name}: manifest step {m['step']} != directory name")
    return m


def committed_steps(root: Path) -> list[int]:
    """Steps with a manifest file, newest first. Cheap: does not parse or verify them."""
    if not root.is_dir():
        return []
    steps = []
    for d in root.iterdir():
        s = parse_step(d.name)
        if s is not None and d.is_dir() and (d / MANIFEST).exists():
            steps.append(s)
    return sorted(steps, reverse=True)
