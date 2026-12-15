# source env/activate.sh  -- this project's env, paths and thread caps (no GPU chosen here)
export IMJ_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this repository
export IMJ=${IMJ:-$PWD}
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "$IMJ/env"
export PYTHONPATH="$IMJ/OneJev:$IMJ_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR="$IMJ/.pip-cache" HF_HOME="$IMJ/.hf" TRITON_CACHE_DIR="$IMJ/.triton"
# thread caps (shared multi-core machine)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export QWEN35="${QWEN35:-$IMJ/models/Qwen3.5-9B}" ELEPHANT="$IMJ/models/elephant-1" DATA="$IMJ/data"
export QWEN35_4B="$IMJ/models/Qwen3.5-4B"   # arm B4 (control for arm F), env/get_qwen35_4b.sh
