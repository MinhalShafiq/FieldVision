"""Stage 0 DDP check: NCCL all-reduce correctness and a short DDP training loop.

Launch with torchrun, one process per GPU:
    torchrun --standalone --nproc_per_node=4 -m fieldvision.ddp_check --out logs/ddp_check.json

Rank 0 writes a JSON summary with the all-reduce result, all-reduce bandwidth and
training throughput. This proves multi-GPU training works before any real job is
queued, independently of ultralytics.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def _allreduce_bandwidth_gbps(numel: int = 64 * 2**20, reps: int = 10) -> float:
    """Bus bandwidth of an fp32 all-reduce, using the nccl-tests convention."""
    tensor = torch.ones(numel, device="cuda")
    for _ in range(3):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / reps
    world = dist.get_world_size()
    bytes_moved = tensor.element_size() * numel * 2 * (world - 1) / world
    return round(bytes_moved / elapsed / 1e9, 1)


def _train_throughput(steps: int = 50, batch: int = 64) -> float:
    """Samples per second (all ranks) for a small conv net under DDP, bf16 autocast."""
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10),
    ).cuda()
    model = DDP(model, device_ids=[torch.cuda.current_device()])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(batch, 3, 256, 256, device="cuda")
    y = torch.randint(0, 10, (batch,), device="cuda")
    for i in range(steps + 5):
        if i == 5:
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return round(steps * batch * dist.get_world_size() / elapsed, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()

    # Correctness: every rank contributes (rank + 1); the sum must be world*(world+1)/2.
    t = torch.tensor([float(rank + 1)], device="cuda")
    dist.all_reduce(t)
    expected = world * (world + 1) / 2
    allreduce_ok = bool(abs(t.item() - expected) < 1e-6)

    bandwidth = _allreduce_bandwidth_gbps()
    throughput = _train_throughput()

    if rank == 0:
        summary = {
            "world_size": world,
            "allreduce_correct": allreduce_ok,
            "allreduce_busbw_gbps": bandwidth,
            "toy_train_samples_per_s": throughput,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        print("OK: DDP check passed" if allreduce_ok else "FAIL: all-reduce result wrong")

    dist.destroy_process_group()
    return 0 if allreduce_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
