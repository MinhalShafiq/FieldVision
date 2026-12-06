#!/bin/bash
# Download the tiny assets the stage 0 smoke test needs, on the login node.
# Compute nodes may not have outbound internet, so nothing is fetched inside jobs.
#
#   bash scripts/fetch_smoke_assets.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${FV_DATA:-${ROOT}/data}"

mkdir -p "${DATA}/smoke" "${DATA}/weights"

if [ ! -d "${DATA}/smoke/coco8/images" ]; then
    curl -sSL -o "${DATA}/smoke/coco8.zip" \
        https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip
    unzip -q -o "${DATA}/smoke/coco8.zip" -d "${DATA}/smoke"
fi

if [ ! -f "${DATA}/weights/yolo11n.pt" ]; then
    curl -sSL -o "${DATA}/weights/yolo11n.pt" \
        https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
fi

echo "Smoke assets ready in ${DATA}"
