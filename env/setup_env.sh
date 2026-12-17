#!/usr/bin/env bash
# Build this project's env and runtime on the training machine. CPU + network only; no GPU is used.
# Mirrors elephant-1's setup.sh (OneJev @81ce62f + serve.patch, constraints.txt), with torch 2.8.0 cu128
# from the PyTorch index instead of the pytorch:2.8.0-cuda12.8 docker image (for machines without Docker).
#   bash env/setup_env.sh            (from $WORKDIR, your working directory)
set -euo pipefail
WORKDIR=${WORKDIR:-$PWD}
ONEJEV=81ce62f1597c91e46767d4d02d6ac2e18534fe94
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
cd "$WORKDIR"
mkdir -p models data runs logs env_logs

# 1. env as a prefix inside the project folder (not a named env in the shared miniconda)
[ -x env/bin/python ] || conda create -y -q -p "$WORKDIR/env" -c conda-forge --override-channels python=3.11 pip
conda activate "$WORKDIR/env"
export PIP_CACHE_DIR="$WORKDIR/.pip-cache"   # /home is full

# 2. elephant-1 repo files (small) + weights
python -m pip install -q "huggingface_hub==2.2.0" hf_xet   # the version in elephant's constraints.txt
if [ ! -f models/elephant-1/model.safetensors ]; then
  HF_HUB_DISABLE_XET=1 hf download baselabs/elephant-1 --local-dir models/elephant-1 --max-workers 4
fi

# 3. OneJev at the pinned commit + serve.patch (exactly as elephant-1/setup.sh)
[ -d OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git
git -C OneJev checkout -q -f $ONEJEV && git -C OneJev clean -fdq && git -C OneJev apply "$WORKDIR/models/elephant-1/serve.patch"
git -C OneJev rev-parse HEAD

# 4. torch for sm_120 (Blackwell): 2.8.0 + cu128, as the elephant image
python -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > env_logs/image-torch.txt
C=models/elephant-1/constraints.txt
python -m pip install -q -c $C -c env_logs/image-torch.txt -e "./OneJev[train]" huggingface_hub hf_xet brotli \
  flash-linear-attention httpx scikit-learn
# causal-conv1d: CUDA kernel for the DeltaNet short convolution. If the machine's nvcc does not match torch's CUDA,
# try the prebuilt wheel / build, and fall back to transformers' torch path if it fails (slower, same math).
if ! python -m pip install -q -c $C -c env_logs/image-torch.txt --no-build-isolation causal-conv1d \
     > env_logs/causal_conv1d.log 2>&1; then
  echo "WARN causal-conv1d did not install (see env_logs/causal_conv1d.log): transformers falls back to torch"
fi
python -m pip freeze > env_logs/pip_freeze.txt
PYTHONPATH="$WORKDIR/OneJev:$(cd "$(dirname "$0")/.." && pwd)" python - <<'EOF'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "peft", peft.__version__)
try:
    import causal_conv1d; print("causal_conv1d", causal_conv1d.__version__)
except Exception as e: print("causal_conv1d MISSING", type(e).__name__)
import fla; print("fla", fla.__version__)
import qev, train.sft  # OneJev + patch importable
print("ENV_OK")
EOF
