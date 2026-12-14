#!/bin/bash
# DDP scaling study on one Roihu node (4 x GH200): 1, 2 and 4 GPUs.
#
# For YOLO11s and YOLO11m, 2 epochs each on the 24,267-image day-clear timing
# subset (scripts/prepare_timing_subset.py), imgsz 640, COCO-pretrained, defaults:
#
#   strong scaling: global batch fixed at 64, split across N GPUs (64/N per GPU)
#   weak scaling:   64 images per GPU, so the global batch is 64*N
#
# N=1 with batch 64 is the shared baseline. Epoch 2 is the steady-state number.
# The 45-minute limit caps the cost at 4 GPUs x 0.75 h = 3 GPU-hours = 600 BU.
#
# Outputs: logs/scaling/summary.json, logs/scaling/gpu_util.csv, runs/scaling/
#
#   sbatch slurm/ddp_scaling.sbatch
#
#SBATCH --job-name=fv-scaling
#SBATCH --account=project_2023066
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=288
#SBATCH --time=00:45:00
#SBATCH --output=logs/scaling/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env/roihu.sh

OUT="${FV_LOGS}/scaling"
RUNS="${FV_RUNS}/scaling"
STAGE="/dev/shm/fv_scaling_job${SLURM_JOB_ID}"
mkdir -p "${OUT}" "${RUNS}"
: > "${OUT}/windows.csv"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 \
    > "${OUT}/gpu_util.csv" &
SMI_PID=$!
trap 'kill ${SMI_PID} 2>/dev/null || true; rm -rf "${STAGE}"' EXIT

echo "== Stage the timing subset into RAM"
mkdir -p "${STAGE}/images"
cp -r "${FV_DATA}/timing/labels" "${STAGE}/"
cp "${FV_DATA}/timing/train.txt" "${FV_DATA}/timing/val.txt" "${STAGE}/"
xargs -a "${FV_DATA}/timing/sources.txt" -P 32 -n 500 cp -t "${STAGE}/images/"
cat > "${STAGE}/dataset.yaml" <<EOF
path: ${STAGE}
train: train.txt
val: val.txt
names: {0: pedestrian, 1: rider, 2: car, 3: truck, 4: bus, 5: bicycle}
EOF

# mode:gpus:global_batch
CONFIGS="base:1:64 strong:2:64 weak:2:128 strong:4:64 weak:4:256"

cd "${FV_DATA}/weights"
for MODEL in yolo11s yolo11m; do
    for CFG in ${CONFIGS}; do
        IFS=: read -r MODE N BATCH <<< "${CFG}"
        DEVICES=$(seq -s, 0 $((N - 1)))
        NAME="${MODEL}_${MODE}_n${N}_b${BATCH}"
        echo "== ${NAME}: devices ${DEVICES}"
        START=$(date +%s)
        yolo detect train model="${MODEL}.pt" data="${STAGE}/dataset.yaml" \
            epochs=2 imgsz=640 batch="${BATCH}" device="${DEVICES}" workers=16 \
            close_mosaic=0 plots=False val=True \
            project="${RUNS}" name="${NAME}" exist_ok=True > "${OUT}/${NAME}.log" 2>&1
        echo "${NAME},${MODEL},${MODE},${N},${BATCH},${START},$(date +%s)" >> "${OUT}/windows.csv"
    done
done
cd "${SLURM_SUBMIT_DIR}"

echo "== Summary"
python - "${RUNS}" "${OUT}" "$(wc -l < "${FV_DATA}/timing/train.txt")" <<'EOF'
import csv, json, sys, datetime as dt
from pathlib import Path
runs, out, n_train = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])

util = []
for row in csv.reader(open(out / "gpu_util.csv")):
    try:
        t = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        util.append((t, int(row[1]), float(row[2])))
    except (ValueError, IndexError):
        pass

results = []
for name, model, mode, n, batch, start, end in csv.reader(open(out / "windows.csv")):
    n, batch, start, end = int(n), int(batch), float(start), float(end)
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(runs / name / "results.csv"))]
    times = [float(r["time"]) for r in rows]
    epoch = times[-1] - times[-2]
    # mean utilisation of the GPUs in use, over the middle half of the run window
    lo, hi = start + (end - start) * 0.25, start + (end - start) * 0.75
    busy = [u for t, i, u in util if lo <= t <= hi and i < n]
    results.append({
        "name": name, "model": model, "mode": mode, "gpus": n, "global_batch": batch,
        "per_gpu_batch": batch // n, "epoch_seconds": round(epoch, 1),
        "images_per_second": round(n_train / epoch, 1),
        "gpu_hours_per_epoch": round(epoch * n / 3600, 4),
        "mean_gpu_util": round(sum(busy) / len(busy), 1) if busy else None,
    })

for model in {r["model"] for r in results}:
    base = next(r for r in results if r["model"] == model and r["gpus"] == 1)
    for r in results:
        if r["model"] != model:
            continue
        r["speedup_vs_1gpu"] = round(r["images_per_second"] / base["images_per_second"], 2)
        r["scaling_efficiency"] = round(r["speedup_vs_1gpu"] / r["gpus"], 2)

(out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
print(f"{'run':28} {'ep s':>6} {'img/s':>7} {'speedup':>8} {'eff':>5} {'util%':>6}")
for r in results:
    print(f"{r['name']:28} {r['epoch_seconds']:6} {r['images_per_second']:7} "
          f"{r['speedup_vs_1gpu']:8} {r['scaling_efficiency']:5} {str(r['mean_gpu_util']):>6}")
EOF
echo "== DONE in ${SECONDS} s"
