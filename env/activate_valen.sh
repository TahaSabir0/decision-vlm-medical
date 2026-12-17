# source env/activate_valen.sh  -- the Valen-Decision-1.5-9B env (arm E); same paths and thread caps as activate.sh
export DVLM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this repository
export WORKDIR=${WORKDIR:-$PWD}
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "$WORKDIR/env-valen"
export PYTHONPATH="$DVLM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR="$WORKDIR/.pip-cache" HF_HOME="$WORKDIR/.hf" TRITON_CACHE_DIR="$WORKDIR/.triton"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export VALEN="$WORKDIR/models/Valen-Decision-1.5-9B" DATA="$WORKDIR/data"
