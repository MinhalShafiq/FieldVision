# Training throughput on Roihu GH200: DDP vs. one GPU per run

Before training the detector population, one epoch was timed in each candidate
layout, so the GPU budget would rest on measurements rather than guesses.

**Setup:**
- 24,267 BDD100K day-clear images, imgsz 640, global batch 64
- COCO-pretrained, Ultralytics 8.4.130 defaults (mosaic kept on)
- 2 epochs per model; epoch 2 is reported as the steady state
- One Roihu node: 4 x NVIDIA GH200, 288 Arm cores
- Jobs: `slurm/timing_epoch.sbatch` and `slurm/timing_single_gpu.sbatch`

| Layout | Model | Steady epoch | GPU-hours / epoch / run | Images / s / GPU | GPU busy |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 run on 4 GPUs (DDP), 16 loader workers/GPU | YOLO11s | 34.9 s | 0.039 | 174 | ~50% |
| 1 run on 4 GPUs (DDP), 64 loader workers/GPU | YOLO11s | 35.2 s | 0.039 | 172 | ~50% |
| 4 runs side by side, 1 GPU each | YOLO11s | 58.0 s | **0.016** | 418 | ~80% |
| 1 run on 4 GPUs (DDP), 16 loader workers/GPU | YOLO11m | 44.6 s | 0.050 | 136 | ~60% |
| 4 runs side by side, 1 GPU each | YOLO11m | 94.4 s | **0.026** | 257 | |

## Finding

For these models, splitting one run across 4 GPUs costs **2.4× (YOLO11s)** and
**1.9× (YOLO11m)** more GPU-hours per epoch than running 4 independent runs
with one GPU each.

Quadrupling the data-loader workers changed nothing, so image loading is not
the bottleneck. With DDP, each GH200 processes only 16 images per step. That is
too little work to amortise per-step overhead (kernel launches, Python
bookkeeping) and the gradient all-reduce across GPUs.

## Decision

The seed population is trained one GPU per run with the full batch of 64
(`slurm/train_detectors.sbatch`), so the recipe is unchanged. Multi-GPU DDP is
characterised separately in the scaling study.
