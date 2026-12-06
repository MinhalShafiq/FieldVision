"""Stage 0 environment report: what hardware and software a job actually sees.

Usage:
    python -m fieldvision.envcheck --out logs/env_report.json

Exits non-zero if CUDA is unavailable or fewer GPUs than --expect-gpus are visible,
so a SLURM job fails loudly instead of silently training on CPU.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
from pathlib import Path


def _version(module_name: str) -> str | None:
    try:
        module = __import__(module_name)
    except Exception:  # noqa: BLE001 - report any import failure as missing
        return None
    return getattr(module, "__version__", "unknown")


def collect() -> dict:
    import torch

    report: dict = {
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "packages": {
            name: _version(name)
            for name in ("torch", "torchvision", "ultralytics", "mlflow", "numpy", "cv2", "scipy")
        },
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "nccl_version": None,
        "gpus": [],
    }
    if torch.cuda.is_available():
        try:
            report["nccl_version"] = ".".join(map(str, torch.cuda.nccl.version()))
        except Exception:  # noqa: BLE001
            pass
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            report["gpus"].append(
                {"index": i, "name": props.name, "memory_gib": round(props.total_memory / 2**30, 1)}
            )
        report["bf16_matmul_tflops"] = _bf16_matmul_tflops()
    return report


def _bf16_matmul_tflops(n: int = 8192, reps: int = 20) -> float:
    """Rough bf16 matmul throughput on GPU 0, as a sanity check that the GPU is real and healthy."""
    import torch

    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return round(2 * n**3 * reps / elapsed / 1e12, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="where to write the JSON report")
    parser.add_argument("--expect-gpus", type=int, default=1)
    args = parser.parse_args(argv)

    report = collect()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if not report["cuda_available"]:
        print("FAIL: CUDA is not available", file=sys.stderr)
        return 1
    if len(report["gpus"]) < args.expect_gpus:
        print(f"FAIL: expected {args.expect_gpus} GPUs, saw {len(report['gpus'])}", file=sys.stderr)
        return 1
    print("OK: environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
