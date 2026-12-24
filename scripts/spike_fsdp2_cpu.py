"""Spike: does FSDP2 (fully_shard) run on CPU + gloo, and how does it shard uneven dim0?

Usage: uv run python scripts/spike_fsdp2_cpu.py [--bf16]
Prints each rank's local shard shape for W = 2, 3, 4. Findings: docs/notes/fsdp2-sharding.md
"""

import os
import socket
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.small = nn.Parameter(torch.randn(2, 8))  # dim0 < W for W=3,4
        self.uneven = nn.Parameter(torch.randn(10, 8))  # 10 % 4 != 0, 10 % 3 != 0
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.small.T @ self.small  # [b,8]
        x = x @ self.uneven.T @ self.uneven
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


def worker(rank: int, world: int, port: int, bf16: bool) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (world,))
    torch.manual_seed(0)
    model = Toy()
    mp_policy = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if bf16
        else MixedPrecisionPolicy()
    )
    for layer in model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model(torch.randn(4, 8)).float().pow(2).mean()
    loss.backward()
    opt.step()
    for name, p in model.named_parameters():
        local = p.to_local()
        print(
            f"W={world} rank={rank} {name:18s} global={tuple(p.shape)} "
            f"local={tuple(local.shape)} placements={p.placements} "
            f"exp_avg={tuple(opt.state[p]['exp_avg'].to_local().shape)}",
            flush=True,
        )
    dist.barrier()
    if rank == 0:
        print(f"W={world} OK loss={loss.item():.4f}", flush=True)
    dist.destroy_process_group()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    bf16 = "--bf16" in sys.argv
    for w in (2, 3, 4):
        mp.spawn(worker, args=(w, free_port(), bf16), nprocs=w, join=True)
