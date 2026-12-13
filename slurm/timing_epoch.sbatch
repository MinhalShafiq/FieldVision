#!/bin/bash
# Timing run: what does one BDD100K training epoch cost on a 4 x GH200 node?
#
# Trains YOLO11s and then YOLO11m for 2 epochs each, from COCO-pretrained weights,
# at imgsz 640, global batch 64, Ultralytics defaults, on the day-clear subset
# prepared by scripts/prepare_timing_subset.py. Epoch 2 is the steady-state number;
# epoch 1 includes warm-up and start-up overhead.
#
# The 30-minute limit caps the cost at 4 GPUs x 0.5 h = 2 GPU-hours = 400 BU.
#
# Outputs:
#   logs/timing/w<WORKERS>/summary.json   seconds and GPU-hours per epoch, per model
#   logs/timing/w<WORKERS>/gpu_util.csv   GPU utilisation every 5 s (is the GPU waiting for data?)
#   runs/timing/w<WORKERS>/<model>/       the ultralytics run folders
#
# Submit from the repository root:   sbatch slurm/timing_epoch.sbatch
# Data-loader workers per GPU (default 16) can be varied to find the bottleneck:
#   sbatch --export=ALL,WORKERS=64 slurm/timing_epoch.sbatch
#
#SBATCH --job-name=fv-timing
#SBATCH --account=project_2023066
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=logs/timing/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env/roihu.sh

WORKERS="${WORKERS:-16}"
TAG="w${WORKERS}"
OUT="${FV_LOGS}/timing/${TAG}"
mkdir -p "${OUT}"
STAGE=/dev/shm/fv_timing
SECONDS=0

echo "== Node $(hostname), job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=index,name --format=csv,noheader

# GPU utilisation log, every 5 s, for the whole job.
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 \
    > "${OUT}/gpu_util.csv" &
SMI_PID=$!
trap 'kill ${SMI_PID} 2>/dev/null || true; rm -rf "${STAGE}"' EXIT

echo "== Stage images and labels into RAM (/dev/shm)"
t0=${SECONDS}
mkdir -p "${STAGE}/images"
cp -r "${FV_DATA}/timing/labels" "${STAGE}/"
cp "${FV_DATA}/timing/train.txt" "${FV_DATA}/timing/val.txt" "${STAGE}/"
xargs -a "${FV_DATA}/timing/sources.txt" -P 32 -n 500 cp -t "${STAGE}/images/"
STAGE_S=$((SECONDS - t0))
echo "staged $(ls "${STAGE}/images" | wc -l) images, $(du -sh "${STAGE}" | cut -f1), in ${STAGE_S} s"

cat > "${STAGE}/dataset.yaml" <<EOF
path: ${STAGE}
train: train.txt
val: val.txt
names: {0: pedestrian, 1: rider, 2: car, 3: truck, 4: bus, 5: bicycle}
EOF

# Run from the weights folder so ultralytics finds the pretrained .pt files locally.
cd "${FV_DATA}/weights"
for MODEL in yolo11s yolo11m; do
    echo "== ${MODEL}: 2 epochs on 4 GPUs"
    t0=${SECONDS}
    yolo detect train model="${MODEL}.pt" data="${STAGE}/dataset.yaml" \
        epochs=2 imgsz=640 batch=64 device=0,1,2,3 workers="${WORKERS}" \
        close_mosaic=0 plots=False \
        project="${FV_RUNS}/timing/${TAG}" name="${MODEL}" exist_ok=True
    echo "${MODEL} wall time: $((SECONDS - t0)) s"
done
cd "${SLURM_SUBMIT_DIR}"

echo "== Summary"
python - "${FV_RUNS}/timing/${TAG}" "${OUT}/summary.json" "${STAGE_S}" \
    "$(wc -l < "${FV_DATA}/timing/train.txt")" "${WORKERS}" <<'EOF'
import csv, json, sys
from pathlib import Path
runs, out = Path(sys.argv[1]), Path(sys.argv[2])
stage_s, n_train, workers = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
summary = {"gpus": 4, "imgsz": 640, "batch": 64, "workers_per_gpu": workers, "train_images": n_train,
           "stage_seconds": stage_s, "models": {}}
for model in ("yolo11s", "yolo11m"):
    path = runs / model / "results.csv"
    if not path.exists():
        continue
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(path))]
    if not rows or "time" not in rows[0]:
        summary["models"][model] = {"note": "no time column in results.csv; use the wall time in the log"}
        continue
    times = [float(r["time"]) for r in rows]          # cumulative seconds, train + val
    per_epoch = [times[0]] + [b - a for a, b in zip(times, times[1:])]
    steady = per_epoch[-1]
    summary["models"][model] = {
        "epoch_seconds": [round(t, 1) for t in per_epoch],
        "steady_epoch_seconds": round(steady, 1),
        "gpu_hours_per_epoch": round(steady * 4 / 3600, 3),
        "bu_per_epoch": round(steady * 4 / 3600 * 200, 1),
        "train_images_per_second": round(n_train / steady, 1),
    }
out.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
EOF
echo "== TIMING DONE in ${SECONDS} s"
