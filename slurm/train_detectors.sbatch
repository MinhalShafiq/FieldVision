#!/bin/bash
# Train part of the detector population: up to 4 runs side by side, one GPU each.
#
# Recipe (decisions D-002 to D-005, D-009): COCO-pretrained, imgsz 640, batch 64,
# Ultralytics defaults, EPOCHS epochs (default 100), trained on det_train and
# validated on det_dev. Layout (D-010): one GPU per run, full batch per GPU.
#
# Each run is named <model>_seed<seed> and lives in runs/det/<name>/. A run that
# was cut off (time limit, cancelled, budget) resumes from its last.pt when it is
# submitted again; a finished run (marked by DONE) is skipped. So resubmitting the
# same command is always safe.
#
# Submit with the runs as model:seed pairs, and as many GPUs as runs:
#   sbatch --gres=gpu:gh200:4 --export=ALL,RUNS="yolo11s:0 yolo11s:1 yolo11s:2 yolo11s:3" \
#       slurm/train_detectors.sbatch
#   sbatch --gres=gpu:gh200:1 --export=ALL,RUNS="yolo11s:4" slurm/train_detectors.sbatch
#
#SBATCH --job-name=fv-train
#SBATCH --account=project_2023066
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=288
#SBATCH --time=36:00:00
#SBATCH --output=logs/train/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env/roihu.sh

: "${RUNS:?set RUNS to a list of model:seed pairs}"
EPOCHS="${EPOCHS:-100}"
read -ra SPECS <<< "${RUNS}"
NGPU=$(nvidia-smi -L | wc -l)
if [ "${#SPECS[@]}" -gt "${NGPU}" ]; then
    echo "FAIL: ${#SPECS[@]} runs but only ${NGPU} GPUs allocated"; exit 1
fi
WORKERS=32          # data-loader workers per run; the node has 72 cores per GPU

YOLO_DIR="${FV_DATA}/yolo_det"           # written by fieldvision.data.yolo_export
# Several 1-GPU jobs can share a node, so images are staged per job. Each run's
# data folder has a fixed path per run name (a run never trains in two jobs at
# once), so a resumed run finds its dataset.yaml at the same place.
STAGE="/dev/shm/fv_det_job${SLURM_JOB_ID}"
RUN_STAGE=/dev/shm/fv_det_runs
DET_RUNS="${FV_RUNS}/det"
KEEP=/projappl/project_2023066/fieldvision/weights   # outside scratch: not purged
LOG="${FV_LOGS}/train/${SLURM_JOB_ID}"
mkdir -p "${DET_RUNS}" "${KEEP}" "${LOG}"
SECONDS=0

echo "== Job ${SLURM_JOB_ID} on $(hostname): ${RUNS} (${EPOCHS} epochs)"
python -m fieldvision.data.splits verify --out splits

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "${LOG}/gpu_util.csv" &
SMI_PID=$!
STAGED_RUNS=()
cleanup() {
    kill "${SMI_PID}" 2>/dev/null || true
    rm -rf "${STAGE}"
    for d in "${STAGED_RUNS[@]}"; do rm -rf "${d}"; done
}
trap cleanup EXIT

echo "== Stage det_train + det_dev images into RAM"
t0=${SECONDS}
mkdir -p "${STAGE}/shared_images"
find "${YOLO_DIR}/images" -name '*.jpg' -print0 \
    | xargs -0 -P 32 -n 500 cp -L -t "${STAGE}/shared_images/"
echo "staged $(ls "${STAGE}/shared_images" | wc -l) images in $((SECONDS - t0)) s"

cd "${FV_DATA}/weights"     # pretrained .pt files live here
PIDS=()
for i in "${!SPECS[@]}"; do
    MODEL="${SPECS[$i]%%:*}"
    SEED="${SPECS[$i]##*:}"
    NAME="${MODEL}_seed${SEED}"
    RUN_DIR="${DET_RUNS}/${NAME}"

    if [ -f "${RUN_DIR}/DONE" ]; then
        echo "${NAME}: already finished, skipping"
        continue
    fi

    # Per-run data folder with a fixed path, so a resumed run finds its data again.
    # Labels are copied per run because ultralytics writes a labels.cache beside them.
    DATA_DIR="${RUN_STAGE}/${NAME}"
    rm -rf "${DATA_DIR}"
    mkdir -p "${DATA_DIR}"
    STAGED_RUNS+=("${DATA_DIR}")
    ln -sfn "${STAGE}/shared_images" "${DATA_DIR}/images"
    cp -r "${YOLO_DIR}/labels" "${DATA_DIR}/"
    cp "${YOLO_DIR}/det_train.txt" "${YOLO_DIR}/det_dev.txt" "${DATA_DIR}/"
    cat > "${DATA_DIR}/dataset.yaml" <<EOF
path: ${DATA_DIR}
train: det_train.txt
val: det_dev.txt
names: {0: pedestrian, 1: rider, 2: car, 3: truck, 4: bus, 5: bicycle}
EOF

    if [ -f "${RUN_DIR}/weights/last.pt" ]; then
        echo "${NAME}: resuming from last.pt on GPU ${i}"
        echo "$(date -Is) resumed in job ${SLURM_JOB_ID}" >> "${RUN_DIR}/RESUMES"
        ARGS=(resume=True model="${RUN_DIR}/weights/last.pt")
    else
        echo "${NAME}: starting on GPU ${i}"
        ARGS=(model="${MODEL}.pt" data="${DATA_DIR}/dataset.yaml"
              epochs="${EPOCHS}" imgsz=640 batch=64 device=0 workers="${WORKERS}"
              seed="${SEED}" plots=True
              project="${DET_RUNS}" name="${NAME}" exist_ok=True)
    fi

    (
        CUDA_VISIBLE_DEVICES=${i} yolo detect train "${ARGS[@]}" \
            > "${LOG}/${NAME}.log" 2>&1 || echo "${NAME}: yolo exited with an error, see ${LOG}/${NAME}.log"
        # Only a run with all EPOCHS rows in results.csv counts as finished.
        rows=0
        [ -f "${RUN_DIR}/results.csv" ] && rows=$(( $(wc -l < "${RUN_DIR}/results.csv") - 1 ))
        if [ "${rows}" -ge "${EPOCHS}" ]; then
            date -Is > "${RUN_DIR}/DONE"
            mkdir -p "${KEEP}/${NAME}"
            cp "${RUN_DIR}/weights/best.pt" "${RUN_DIR}/weights/last.pt" \
               "${RUN_DIR}/results.csv" "${RUN_DIR}/args.yaml" "${KEEP}/${NAME}/"
            echo "${NAME}: finished ${rows} epochs; weights copied to ${KEEP}/${NAME}"
        else
            echo "${NAME}: stopped after ${rows} epochs; resubmit to resume"
        fi
    ) &
    PIDS+=($!)
done

# Wait only for the training runs, not for the nvidia-smi logger.
[ "${#PIDS[@]}" -gt 0 ] && wait "${PIDS[@]}"
echo "== Job done in ${SECONDS} s"
