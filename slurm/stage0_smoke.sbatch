#!/bin/bash
# Stage 0 smoke test on one Roihu GPU node (4 x GH200, aarch64).
#
# Passes when:
#   1. torch sees CUDA and 4 GPUs              -> logs/stage0/env_report.json
#   2. NCCL all-reduce is correct under DDP    -> logs/stage0/ddp_check.json
#   3. ultralytics trains 1 epoch on 4 GPUs    -> runs/stage0/yolo_smoke/
#
# Submit from the repository root:
#   sbatch slurm/stage0_smoke.sbatch
#
#SBATCH --job-name=fv-stage0
#SBATCH --account=project_2023066
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=00:15:00
#SBATCH --output=logs/stage0/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env/roihu.sh

OUT="${FV_LOGS}/stage0"
mkdir -p "${OUT}"

echo "== Node: $(hostname)  arch: $(uname -m)  job: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

echo "== Outbound internet from compute node?"
if curl -sSI --max-time 10 https://github.com >/dev/null; then
    echo "internet: yes" | tee "${OUT}/internet.txt"
else
    echo "internet: no" | tee "${OUT}/internet.txt"
fi

echo "== 1. Environment report"
python -m fieldvision.envcheck --out "${OUT}/env_report.json" --expect-gpus 4

echo "== 2. DDP all-reduce and toy training on 4 GPUs"
torchrun --standalone --nproc_per_node=4 -m fieldvision.ddp_check --out "${OUT}/ddp_check.json"

echo "== 3. Ultralytics: 1 epoch on coco8 with 4-GPU DDP"
# coco8 and yolo11n.pt (used by ultralytics' AMP self-check) were pre-downloaded
# into ${FV_DATA} on the login node; see scripts/fetch_smoke_assets.sh.
DATA_YAML="${OUT}/coco8_smoke.yaml"
cat > "${DATA_YAML}" <<EOF
path: ${FV_DATA}/smoke/coco8
train: images/train
val: images/val
names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: airplane, 5: bus, 6: train, 7: truck, 8: boat, 9: traffic light, 10: fire hydrant, 11: stop sign, 12: parking meter, 13: bench, 14: bird, 15: cat, 16: dog, 17: horse, 18: sheep, 19: cow, 20: elephant, 21: bear, 22: zebra, 23: giraffe, 24: backpack, 25: umbrella, 26: handbag, 27: tie, 28: suitcase, 29: frisbee, 30: skis, 31: snowboard, 32: sports ball, 33: kite, 34: baseball bat, 35: baseball glove, 36: skateboard, 37: surfboard, 38: tennis racket, 39: bottle, 40: wine glass, 41: cup, 42: fork, 43: knife, 44: spoon, 45: bowl, 46: banana, 47: apple, 48: sandwich, 49: orange, 50: broccoli, 51: carrot, 52: hot dog, 53: pizza, 54: donut, 55: cake, 56: chair, 57: couch, 58: potted plant, 59: bed, 60: dining table, 61: toilet, 62: tv, 63: laptop, 64: mouse, 65: remote, 66: keyboard, 67: cell phone, 68: microwave, 69: oven, 70: toaster, 71: sink, 72: refrigerator, 73: book, 74: clock, 75: vase, 76: scissors, 77: teddy bear, 78: hair drier, 79: toothbrush}
EOF
# Run from the weights folder so the AMP check finds yolo11n.pt locally.
(
    cd "${FV_DATA}/weights"
    yolo detect train model=yolo11s.yaml data="${DATA_YAML}" epochs=1 imgsz=640 \
        batch=16 device=0,1,2,3 workers=4 plots=False \
        project="${FV_RUNS}/stage0" name=yolo_smoke exist_ok=True
)

echo "== STAGE 0 PASSED"
