# source env/activate.sh  -- this project's env, paths and thread caps (no GPU chosen here)
export DVLM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this repository
export WORKDIR=${WORKDIR:-$PWD}
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "$WORKDIR/env"
export PYTHONPATH="$WORKDIR/OneJev:$DVLM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR="$WORKDIR/.pip-cache" HF_HOME="$WORKDIR/.hf" TRITON_CACHE_DIR="$WORKDIR/.triton"
# thread caps (shared multi-core machine)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export QWEN35="${QWEN35:-$WORKDIR/models/Qwen3.5-9B}" ELEPHANT="$WORKDIR/models/elephant-1" DATA="$WORKDIR/data"
export QWEN35_4B="$WORKDIR/models/Qwen3.5-4B"   # arm B4 (control for arm F), env/get_qwen35_4b.sh
