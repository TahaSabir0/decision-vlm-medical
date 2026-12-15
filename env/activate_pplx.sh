# source env/activate_pplx.sh  -- the pplx-decider-flash-v1.3 env (probe); same paths and thread caps as activate.sh
export IMJ_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this repository
export IMJ=${IMJ:-$PWD}
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "$IMJ/env-pplx"
export PYTHONPATH="$IMJ_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR="$IMJ/.pip-cache" HF_HOME="$IMJ/.hf" TRITON_CACHE_DIR="$IMJ/.triton"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PPLX="$IMJ/models/pplx-decider-flash-v1.3" DATA="$IMJ/data"
