# DDP scaling on Roihu GH200 (1, 2, 4 GPUs)

Job `slurm/ddp_scaling.sbatch` (SLURM job 3974720). Raw numbers: `ddp_scaling.json`.

**Setup:**
- 24,267 BDD100K day-clear images, imgsz 640, COCO-pretrained, Ultralytics 8.4.130 defaults
- 2 epochs per configuration; epoch 2 is reported
- One node: 4 x NVIDIA GH200, PyTorch DDP via Ultralytics

**Two regimes:**
- **Strong scaling:** the global batch stays at 64 and is split across N GPUs.
  Same recipe, so does it finish faster?
- **Weak scaling:** 64 images per GPU, so the global batch is 64·N. How much
  more data can N GPUs process?

Speedup = throughput ÷ 1-GPU throughput. Efficiency = speedup ÷ N (1.0 is perfect).
GPU util is the mean utilisation of the GPUs in use, over the middle half of each run.

| Model | Regime | GPUs | Batch / GPU | Epoch (s) | Images/s | Speedup | Efficiency | GPU util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | baseline | 1 | 64 | 59.1 | 410 | 1.00 | 1.00 | 73% |
| YOLO11s | strong | 2 | 32 | 51.1 | 475 | 1.16 | 0.58 | 57% |
| YOLO11s | strong | 4 | 16 | 43.9 | 553 | 1.35 | 0.34 | 53% |
| YOLO11s | weak | 2 | 64 | 32.1 | 755 | 1.84 | 0.92 | 67% |
| YOLO11s | weak | 4 | 64 | 17.5 | 1,387 | 3.38 | 0.84 | 55% |
| YOLO11m | baseline | 1 | 64 | 94.2 | 258 | 1.00 | 1.00 | 86% |
| YOLO11m | strong | 2 | 32 | 63.5 | 382 | 1.48 | 0.74 | 70% |
| YOLO11m | strong | 4 | 16 | 54.0 | 450 | 1.75 | 0.44 | 59% |
| YOLO11m | weak | 2 | 64 | 48.9 | 496 | 1.93 | 0.96 | 82% |
| YOLO11m | weak | 4 | 64 | 25.4 | 955 | 3.71 | 0.93 | 71% |

## What it shows

- **DDP scales well when each GPU keeps a full batch.** Weak scaling reaches
  3.4× (YOLO11s) and 3.7× (YOLO11m) on 4 GPUs, at 84–93% efficiency.
- **DDP barely helps a fixed small batch.** Splitting 64 images over 4 GPUs gives
  only 1.35× (YOLO11s) and 1.75× (YOLO11m). With 16 images per GH200,
  per-step overhead and the gradient all-reduce dominate.
- **Bigger models scale better.** YOLO11m beats YOLO11s in every multi-GPU row:
  more compute per step hides the fixed costs.
- **Consequence for this project:** the seed population keeps the recipe's batch
  of 64, so it is trained one GPU per run (see `training_throughput.md`). DDP would
  be the right tool for a larger global batch, or a model too slow for one GPU.

**Limits:**
- 8 GPUs across two nodes was not measured: the Ultralytics trainer runs DDP
  within a single node only.
- Absolute epoch times vary by roughly ±20% between jobs and nodes. The 4-GPU
  strong-scaling YOLO11s epoch took 34.9 s in an earlier timing job and 43.9 s
  here, so compare ratios within this table rather than across jobs.
