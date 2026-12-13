#!/bin/bash
# Timing run, layout B: four independent single-GPU trainings side by side on one
# node, each with the full batch of 64, instead of one 4-GPU DDP training.
#
# The recipe is identical to slurm/timing_epoch.sbatch (COCO-pretrained, imgsz 640,
# batch 64, Ultralytics defaults, 2 epochs, mosaic kept on). Only the layout differs:
# every GPU now gets 64 images per step instead of 16, and no gradient sync is needed.
# Compare logs/timing/single/summary.json with logs/timing/w16/summary.json.
#
# Four runs of each model are started together, YOLO11s first, then YOLO11m.
# The 30-minute limit caps the cost at 400 BU.
#
#   sbatch slurm/timing_single_gpu.sbatch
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

OUT="${FV_LOGS}/timing/single"
RUNS="${FV_RUNS}/timing/single"
mkdir -p "${OUT}" "${RUNS}"
STAGE=/dev/shm/fv_timing
SECONDS=0

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 \
    > "${OUT}/gpu_util.csv" &
SMI_PID=$!
trap 'kill ${SMI_PID} 2>/dev/null || true; rm -rf "${STAGE}"' EXIT

echo "== Stage images into RAM once; each run gets its own labels folder"
t0=${SECONDS}
mkdir -p "${STAGE}/shared_images"
xargs -a "${FV_DATA}/timing/sources.txt" -P 32 -n 500 cp -t "${STAGE}/shared_images/"
for i in 0 1 2 3; do
    # ultralytics finds labels by replacing /images/ with /labels/ in each image
    # path, and writes a labels.cache next to them. Separate folders per run keep
    # four simultaneous runs from writing the same cache file.
    mkdir -p "${STAGE}/run${i}"
    ln -s "${STAGE}/shared_images" "${STAGE}/run${i}/images"
    cp -r "${FV_DATA}/timing/labels" "${STAGE}/run${i}/"
    cp "${FV_DATA}/timing/train.txt" "${FV_DATA}/timing/val.txt" "${STAGE}/run${i}/"
    cat > "${STAGE}/run${i}/dataset.yaml" <<EOF
path: ${STAGE}/run${i}
train: train.txt
val: val.txt
names: {0: pedestrian, 1: rider, 2: car, 3: truck, 4: bus, 5: bicycle}
EOF
done
STAGE_S=$((SECONDS - t0))
echo "staged in ${STAGE_S} s"

cd "${FV_DATA}/weights"
for MODEL in yolo11s yolo11m; do
    echo "== ${MODEL}: 4 single-GPU runs side by side"
    t0=${SECONDS}
    PIDS=()
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=${i} yolo detect train model="${MODEL}.pt" \
            data="${STAGE}/run${i}/dataset.yaml" \
            epochs=2 imgsz=640 batch=64 device=0 workers=32 \
            close_mosaic=0 plots=False seed=${i} \
            project="${RUNS}" name="${MODEL}_gpu${i}" exist_ok=True \
            > "${OUT}/${MODEL}_gpu${i}.log" 2>&1 &
        PIDS+=($!)
    done
    # Wait only for the training runs: a bare `wait` would also wait for the
    # nvidia-smi logger, which never exits, and idle the node until the time limit.
    wait "${PIDS[@]}"
    echo "${MODEL}: all 4 runs finished, wall time $((SECONDS - t0)) s"
done
cd "${SLURM_SUBMIT_DIR}"

echo "== Summary"
python - "${RUNS}" "${OUT}/summary.json" "$(wc -l < "${FV_DATA}/timing/train.txt")" <<'EOF'
import csv, json, sys
from pathlib import Path
runs, out, n_train = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
summary = {"layout": "4 x single-GPU runs side by side", "imgsz": 640, "batch_per_run": 64,
           "train_images": n_train, "models": {}}
for model in ("yolo11s", "yolo11m"):
    steady = []
    for i in range(4):
        rows = [{k.strip(): v for k, v in r.items()}
                for r in csv.DictReader(open(runs / f"{model}_gpu{i}" / "results.csv"))]
        times = [float(r["time"]) for r in rows]
        steady.append(times[-1] - times[-2])
    mean = sum(steady) / len(steady)
    summary["models"][model] = {
        "steady_epoch_seconds_per_run": [round(s, 1) for s in steady],
        "mean_steady_epoch_seconds": round(mean, 1),
        # each run holds one GPU for `mean` seconds per epoch
        "gpu_hours_per_epoch_per_run": round(mean / 3600, 3),
        "bu_per_epoch_per_run": round(mean / 3600 * 200, 1),
        "train_images_per_second_per_gpu": round(n_train / mean, 1),
    }
out.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
EOF
echo "== DONE in ${SECONDS} s"
