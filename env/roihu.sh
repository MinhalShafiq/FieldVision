# Source this file in every Roihu job and interactive session:
#   source env/roihu.sh
#
# GPU nodes on Roihu are aarch64 (4 x GH200). CSC's python-pytorch module is an
# Apptainer container that already ships torch, torchrun, ultralytics, mlflow and
# pytest, so no virtual environment is needed. The repository's own package is
# put on PYTHONPATH instead of being pip-installed.

# Jobs submitted from the x86 login node inherit its x86_64 MODULEPATH, which
# would load the CPU-only x86 container on an ARM GPU node and fail. On aarch64,
# point every module directory at its aarch64 twin and drop any that do not exist.
if [ "$(uname -m)" = "aarch64" ]; then
    _fv_paths=""
    IFS=':' read -ra _fv_dirs <<< "${MODULEPATH}"
    for _d in "${_fv_dirs[@]}"; do
        _d="${_d//\/x86_64/\/aarch64}"
        [ -d "${_d}" ] && _fv_paths="${_fv_paths:+${_fv_paths}:}${_d}"
    done
    export MODULEPATH="${_fv_paths}"
    unset _fv_paths _fv_dirs _d
fi

module --force purge >/dev/null 2>&1 || true
module load python-pytorch/2.13

# Repository root: the directory that contains this env/ folder.
export FV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${FV_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Data, runs and logs live outside git (see .gitignore).
# Override FV_DATA to point at a shared copy of BDD100K if you have one.
export FV_DATA="${FV_DATA:-${FV_ROOT}/data}"
export FV_RUNS="${FV_RUNS:-${FV_ROOT}/runs}"
export FV_LOGS="${FV_LOGS:-${FV_ROOT}/logs}"
mkdir -p "${FV_DATA}" "${FV_RUNS}" "${FV_LOGS}"

# Keep ultralytics settings and downloads inside the project, not $HOME (15 GB quota).
export YOLO_CONFIG_DIR="${FV_ROOT}/.ultralytics"
mkdir -p "${YOLO_CONFIG_DIR}"

# MLflow tracking store: a SQLite database in the project (the plain-folder
# backend is deprecated and ultralytics skips tracking with it). Exported to the
# repository as a committed artifact at release time.
export MLFLOW_TRACKING_URI="sqlite:///${FV_ROOT}/mlflow.db"

# One OpenMP thread per process; dataloader workers provide the parallelism.
export OMP_NUM_THREADS=1
