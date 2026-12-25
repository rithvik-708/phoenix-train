"""What goes into a checkpoint, and putting it back.

Tensors are flattened to string keys:
    model/<fqn>              parameters and persistent buffers
    optim/<fqn>/<state key>  optimizer state, keyed by the parameter's FQN (never by index/id)

For each tensor this rank knows its rectangle in the global tensor. FSDP2 shards dim 0 with
torch.chunk semantics (docs/notes/fsdp2-sharding.md): chunk = ceil(n/W), rank r holds rows
[min(r*chunk, n), min((r+1)*chunk, n)), so trailing ranks can hold zero rows. Replicated tensors
(plain tensors such as Adam's scalar `step`, or DTensors with Replicate) are written once, by
the rank assign_writers picks.

Everything else (optimizer hyper-parameters, scheduler, loader, RNG) is JSON: no pickle in a
checkpoint, so loading one never executes code.
"""

from __future__ import annotations

import base64
import dataclasses
import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from phoenix.ckpt.commit import REPLICATE, SHARD0
from phoenix.ckpt.format import align_up
from phoenix.ckpt.reshard import chunk_rows


@dataclass
class TensorEntry:
    key: str
    local: torch.Tensor  # this rank's piece (live tensor, not a copy)
    global_shape: list[int]
    global_offsets: list[int]
    placement: str  # SHARD0 | REPLICATE
    write: bool  # does this rank write the chunk (False for replicas on rank > 0)


def rectangle(t: torch.Tensor, rank: int) -> tuple[torch.Tensor, list[int], list[int], str]:
    if isinstance(t, DTensor):
        if t.device_mesh.ndim != 1:
            raise NotImplementedError("only 1-D meshes (pure FSDP) are supported")
        (pl,) = t.placements
        local = t.to_local()
        gshape = list(t.shape)
        if isinstance(pl, Replicate):
            return local, gshape, [0] * len(gshape), REPLICATE
        if isinstance(pl, Shard) and pl.dim == 0:
            n, w = gshape[0], t.device_mesh.size()
            chunk = math.ceil(n / w)
            start = min(rank * chunk, n)
            rows = min(start + chunk, n) - start
            if list(local.shape) != [rows, *gshape[1:]]:
                raise RuntimeError(
                    f"local shard {list(local.shape)} != torch.chunk rows {rows} of {gshape}: "
                    "FSDP2 sharding changed; see docs/notes/fsdp2-sharding.md"
                )
            return local, gshape, [start] + [0] * (len(gshape) - 1), SHARD0
        raise NotImplementedError(f"placement {pl} not supported")
    return t, list(t.shape), [0] * t.ndim, REPLICATE


def _entry(key: str, t: torch.Tensor, rank: int) -> TensorEntry:
    local, gshape, offs, placement = rectangle(t, rank)
    return TensorEntry(key, local, gshape, offs, placement, placement == SHARD0 or rank == 0)


def assign_writers(
    entries: list[TensorEntry], rank: int, world_size: int, balanced: bool = True
) -> list[TensorEntry]:
    """Pick one writer for every replicated tensor (SPEC §3.2 dedup). Sharded tensors are
    always written by their owner.

    balanced=False: rank 0 writes them all (week 3). balanced=True: worst-fit, biggest first to
    the rank with the fewest bytes so far, counting each rank's sharded bytes. A pure function
    of keys, shapes, dtypes and W, which every rank knows, so it needs no collective and every
    rank reaches the same assignment.
    """
    if not balanced or world_size == 1:
        return [dataclasses.replace(e, write=e.placement == SHARD0 or rank == 0) for e in entries]
    load = [0] * world_size
    for e in entries:
        if e.placement == SHARD0:
            row = e.local.element_size() * math.prod(e.global_shape[1:])
            for r in range(world_size):
                load[r] += align_up(chunk_rows(e.global_shape[0], world_size, r)[1] * row)
    reps = [e for e in entries if e.placement != SHARD0]
    owner: dict[str, int] = {}
    for e in sorted(reps, key=lambda e: (-e.local.numel() * e.local.element_size(), e.key)):
        r = min(range(world_size), key=lambda r: (load[r], r))
        owner[e.key] = r
        load[r] += align_up(e.local.numel() * e.local.element_size())
    return [
        dataclasses.replace(e, write=e.placement == SHARD0 or owner[e.key] == rank) for e in entries
    ]


def param_fqns(model: torch.nn.Module) -> dict[int, str]:
    return {id(p): n for n, p in model.named_parameters()}


def model_entries(model: torch.nn.Module, rank: int) -> list[TensorEntry]:
    persistent = set(model.state_dict().keys())
    out = [_entry(f"model/{n}", p, rank) for n, p in model.named_parameters()]
    out += [_entry(f"model/{n}", b, rank) for n, b in model.named_buffers() if n in persistent]
    return out


def optim_entries(
    model: torch.nn.Module, opt: torch.optim.Optimizer, rank: int
) -> tuple[list[TensorEntry], dict[str, Any]]:
    """Optimizer state tensors, plus non-tensor per-param state as JSON (empty for AdamW)."""
    fqn = param_fqns(model)
    out: list[TensorEntry] = []
    extra: dict[str, Any] = {}
    for p, st in opt.state.items():
        name = fqn[id(p)]
        for k, v in sorted(st.items()):
            if isinstance(v, torch.Tensor):
                out.append(_entry(f"optim/{name}/{k}", v, rank))
            else:
                extra.setdefault(name, {})[k] = v
    return out, extra


def param_groups_json(model: torch.nn.Module, opt: torch.optim.Optimizer) -> list[dict[str, Any]]:
    """Hyper-parameters per group (including the scheduled `lr`), params named by FQN."""
    fqn = param_fqns(model)
    groups = []
    for g in opt.param_groups:
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items() if k != "params"}
        d["params"] = [fqn[id(p)] for p in g["params"]]
        groups.append(d)
    return groups


def restore_param_groups(
    model: torch.nn.Module, opt: torch.optim.Optimizer, groups: list[dict[str, Any]]
) -> None:
    """LambdaLR.load_state_dict does not touch param_groups["lr"]: restore it from here."""
    fqn = param_fqns(model)
    if len(groups) != len(opt.param_groups):
        raise ValueError(
            f"checkpoint has {len(groups)} param groups, optimizer has {len(opt.param_groups)}"
        )
    for saved, g in zip(groups, opt.param_groups, strict=True):
        if saved["params"] != [fqn[id(p)] for p in g["params"]]:
            raise ValueError("param group membership differs from the checkpoint")
        for k, v in saved.items():
            if k == "params":
                continue
            g[k] = tuple(v) if isinstance(g.get(k), tuple) else v


# ----------------------------------------------------------------------------- RNG


def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.numpy().tobytes()).decode()


def _unb64(s: str) -> torch.Tensor:
    return torch.frombuffer(bytearray(base64.b64decode(s)), dtype=torch.uint8).clone()


def rng_state() -> dict[str, Any]:
    py = random.getstate()
    name, keys, pos, has_gauss, gauss = np.random.get_state(legacy=True)  # type: ignore[misc]
    out: dict[str, Any] = {
        "python": [py[0], list(py[1]), py[2]],
        "numpy": [name, keys.tolist(), int(pos), int(has_gauss), float(gauss)],
        "torch": _b64(torch.get_rng_state()),
    }
    if torch.cuda.is_available():
        out["cuda"] = [_b64(s) for s in torch.cuda.get_rng_state_all()]
    return out


def set_rng_state(s: dict[str, Any]) -> None:
    v, keys, gauss = s["python"]
    random.setstate((v, tuple(keys), gauss))
    name, keys, pos, has_gauss, cached = s["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(_unb64(s["torch"]))
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_unb64(x) for x in s["cuda"]])


def reseed_rng(seed: int, step: int, rank: int) -> None:
    """Used when a checkpoint is loaded at a different world size: per-rank RNG streams have no
    meaningful mapping onto a different set of ranks, so each rank gets a fresh stream that is a
    deterministic function of (seed, step, rank)."""
    import hashlib

    digest = hashlib.sha256(f"phoenix-rng:{seed}:{step}:{rank}".encode()).digest()
    s = int.from_bytes(digest[:8], "little")
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s % 2**63)
