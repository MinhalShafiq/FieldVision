# Source this file in every Lehmus job and interactive session:
#   source env/lehmus.sh
#
# Lehmus (University of Oulu): x86_64; GPU nodes have 2 x NVIDIA A30 (24 GB) each
# in partitions normal and interactive, SLURM account oy. Python comes from a
# conda environment with the same pinned versions as the Roihu container:
#
#   module load anaconda/2024.06
#   conda create -p "$HOME/envs/fieldvision" python=3.12
#   pip install torch==2.13.0 torchvision --index-url https://download.pytorch.org/whl/cu126
#   pip install ultralytics==8.4.130 mlflow==3.15.2 pytest pyyaml xgboost==3.5.0
#
# Override FV_ENV to use an environment somewhere else.

export FV_ENV="${FV_ENV:-${HOME}/envs/fieldvision}"
if [ ! -x "${FV_ENV}/bin/python" ]; then
    echo "env/lehmus.sh: no Python environment at ${FV_ENV} (see the comment at the top)" >&2
    return 1
fi
export PATH="${FV_ENV}/bin:${PATH}"

# Repository root: the directory that contains this env/ folder.
export FV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${FV_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Data, runs and logs live outside git (see .gitignore).
export FV_DATA="${FV_DATA:-${FV_ROOT}/data}"
export FV_RUNS="${FV_RUNS:-${FV_ROOT}/runs}"
export FV_LOGS="${FV_LOGS:-${FV_ROOT}/logs}"
mkdir -p "${FV_DATA}" "${FV_RUNS}" "${FV_LOGS}"

# Keep ultralytics settings and downloads inside the project.
export YOLO_CONFIG_DIR="${FV_ROOT}/.ultralytics"
mkdir -p "${YOLO_CONFIG_DIR}"

# torch.hub cache (DINOv2 code and weights), inside the project so GPU jobs
# find it without internet access.
export TORCH_HOME="${FV_ROOT}/.torch"
mkdir -p "${TORCH_HOME}"

# MLflow tracking store: the same SQLite database as on Roihu.
export MLFLOW_TRACKING_URI="sqlite:///${FV_ROOT}/mlflow.db"

# One OpenMP thread per process; dataloader workers provide the parallelism.
export OMP_NUM_THREADS=1
