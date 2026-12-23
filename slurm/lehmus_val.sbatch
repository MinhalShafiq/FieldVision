#!/bin/bash
# Re-validate trained detectors on det_dev on one Lehmus A30 (Ultralytics val,
# the same settings as during training) to check they reproduce across machines.
#
#   sbatch --export=ALL,RUNS="yolo11s_seed0:last" slurm/lehmus_val.sbatch
#
#SBATCH --job-name=fv-val
#SBATCH --account=oy
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/val/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env/lehmus.sh
RUNS="${RUNS:?set RUNS, e.g. RUNS=\"yolo11s_seed0:last\"}"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for RUN in ${RUNS}; do
    NAME="${RUN%%:*}"; CKPT="${RUN##*:}"
    echo "== ${NAME} ${CKPT} (training-time det_dev at epoch 100:" \
         "$(tail -1 "${FV_RUNS}/det/${NAME}/results.csv" | cut -d, -f7-9))"
    yolo detect val model="${FV_RUNS}/det/${NAME}/weights/${CKPT}.pt" \
        data="${FV_DATA}/yolo_det/dataset.yaml" imgsz=640 batch=32 device=0 \
        workers=8 plots=False project="${FV_ROOT}/outputs/val" name="${NAME}_${CKPT}" \
        exist_ok=True 2>&1 | grep -E "^\s+(all|pedestrian|rider) |Speed"
done
