"""GPU-hours and billing-unit ledger for this project, from SLURM accounting.

    python3 scripts/gpu_ledger.py --budget-bu 10000 [--since 2026-12-01] [--markdown docs/gpu_ledger.md]

CSC bills GPU jobs on Roihu at 200 GPU BU per reserved GPU per hour; CPU cores
and memory on GPU partitions are not billed separately
(https://docs.csc.fi/supercomputing/hpc-billing/). Failed and cancelled jobs are
billed for the time they ran, so they are included.

Jobs are grouped by name prefix (`fv-stage0`, `fv-train-...`), so give every
SLURM job a name that starts with its stage.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

BU_PER_GPU_HOUR = 200


def gpu_jobs(since: str) -> list[dict]:
    out = subprocess.run(
        ["sacct", "-X", "-n", "-P", "-S", since,
         "--format=JobID,JobName,Partition,AllocTRES,ElapsedRaw,State,Start"],
        check=True, capture_output=True, text=True,
    ).stdout
    jobs = []
    for line in out.splitlines():
        job_id, name, partition, tres, elapsed, state, start = line.split("|")
        gpus = 0
        for item in tres.split(","):
            if item.startswith("gres/gpu") and "=" in item:
                gpus = max(gpus, int(item.split("=")[1]))
        if gpus == 0:
            continue
        hours = int(elapsed or 0) / 3600
        jobs.append({
            "id": job_id, "name": name, "partition": partition, "gpus": gpus,
            "gpu_hours": gpus * hours, "bu": gpus * hours * BU_PER_GPU_HOUR,
            "state": state.split()[0], "start": start,
        })
    return jobs


def render(jobs: list[dict], budget: float) -> str:
    used_bu = sum(j["bu"] for j in jobs)
    used_h = sum(j["gpu_hours"] for j in jobs)
    by_stage: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for j in jobs:
        stage = j["name"].split("-")[1] if j["name"].startswith("fv-") else j["name"]
        by_stage[stage][0] += j["gpu_hours"]
        by_stage[stage][1] += j["bu"]
        by_stage[stage][2] += 1

    lines = [
        "# GPU ledger",
        "",
        f"Billing: {BU_PER_GPU_HOUR} GPU BU per GPU-hour. Budget: {budget:,.0f} BU "
        f"({budget / BU_PER_GPU_HOUR:,.1f} GPU-hours).",
        "",
        f"**Used: {used_h:,.2f} GPU-hours = {used_bu:,.0f} BU "
        f"({100 * used_bu / budget:.1f}% of budget). "
        f"Remaining: {budget - used_bu:,.0f} BU = {(budget - used_bu) / BU_PER_GPU_HOUR:,.1f} GPU-hours.**",
        "",
        "## By stage",
        "",
        "| Stage | Jobs | GPU-hours | BU |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage, (h, bu, n) in sorted(by_stage.items()):
        lines.append(f"| {stage} | {n} | {h:.2f} | {bu:,.0f} |")
    lines += ["", "## Jobs", "", "| Job | Name | Partition | GPUs | GPU-hours | BU | State | Start |",
              "| --- | --- | --- | ---: | ---: | ---: | --- | --- |"]
    for j in jobs:
        lines.append(
            f"| {j['id']} | {j['name']} | {j['partition']} | {j['gpus']} | "
            f"{j['gpu_hours']:.3f} | {j['bu']:,.1f} | {j['state']} | {j['start']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget-bu", type=float, required=True)
    parser.add_argument("--since", default="2026-12-01")
    parser.add_argument("--markdown", type=Path, help="also write the ledger to this file")
    args = parser.parse_args(argv)

    text = render(gpu_jobs(args.since), args.budget_bu)
    print(text)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
