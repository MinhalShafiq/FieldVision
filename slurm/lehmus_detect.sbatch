#!/bin/bash
# Run trained detectors on non-sealed splits on one Lehmus A30 and save raw
# detections (fieldvision.detect).
#
#   sbatch --export=ALL,RUNS="yolo11s_seed0:last yolo11s_seed0:best" slurm/lehmus_detect.sbatch
#
# RUNS:   space-separated <run name>:<best|last>, from runs/det/<run name>/weights/
# SPLITS: defaults to the four non-sealed splits used to fix the pre-registration
# Outputs: outputs/detections/<run name>_<best|last>/<split>.npz and meta.json
#
#SBATCH --job-name=fv-detect
#SBATCH --account=oy
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/detect/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env/lehmus.sh

RUNS="${RUNS:?set RUNS, e.g. RUNS=\"yolo11s_seed0:last\"}"
SPLITS="${SPLITS:-det_dev night_dev rain_probe snow_probe}"

echo "== $(hostname), job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'device', torch.cuda.get_device_name(0))"

for RUN in ${RUNS}; do
    NAME="${RUN%%:*}"
    CKPT="${RUN##*:}"
    echo "== ${NAME} ${CKPT}"
    python -m fieldvision.detect \
        --weights "${FV_RUNS}/det/${NAME}/weights/${CKPT}.pt" \
        --splits ${SPLITS} --data "${FV_DATA}" \
        --out "${FV_ROOT}/outputs/detections/${NAME}_${CKPT}" \
        --device 0 --batch 32 2>&1 | grep -v "WARNING"
done
echo "== DONE in ${SECONDS} s"
