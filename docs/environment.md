# Compute environment

All training and evaluation runs on CSC **Roihu** GPU nodes. Verified by the
stage-0 smoke test (`slurm/stage0_smoke.sbatch`).

| Component | Version / value |
| --- | --- |
| Node | aarch64, 4 x NVIDIA GH200 120GB (95 GiB usable per GPU) |
| Driver | 615.71.09 |
| Container | CSC module `python-pytorch/2.13` (Apptainer) |
| Python | 3.12.14 |
| PyTorch | 2.13.0+cu130 |
| CUDA / cuDNN / NCCL | 13.0 / 9.2 / 2.29.7 |
| Ultralytics | 8.4.130 |
| MLflow | 3.15.2 |

Measured on one node:

| Check | Result |
| --- | --- |
| bf16 matmul, 1 GPU (8192^3) | about 627 TFLOPS |
| NCCL all-reduce bus bandwidth, 4 GPUs, 256 MiB fp32 | about 327 GB/s |
| Ultralytics YOLO11s, 4-GPU DDP, 1 epoch on coco8 with AMP | passes |

Notes:

* Jobs are submitted from the x86 login node. `env/roihu.sh` switches the module
  path to the aarch64 tree so the GPU container loads on the compute node.
* Image reads from Lustre scratch measured about 45 MB/s per stream in the smoke
  test, so training jobs should stage the dataset into node memory (`/dev/shm`)
  before training.
