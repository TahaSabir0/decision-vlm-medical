#!/usr/bin/env bash
# Build the pplx-decider-flash-v1.3 env (zero-shot probe) on the training machine. CPU + network only; no GPU is used.
# Pins = the checkpoint's requirements.txt (torch 2.14.0, torchvision 0.29.0, transformers 5.17.0, safetensors 0.8.0,
# pillow 12.3.0, huggingface-hub 1.31.0). Separate from env/, env-d1, env-valen.
#   bash env/setup_env_pplx.sh            (from $WORKDIR, your working directory)
set -euo pipefail
WORKDIR=${WORKDIR:-$PWD}
PPLX_REVISION=d06fb3f2d97e0a52325a0d463c450cf0338f44fe   # = decision_vlm/score_pplx.py PPLX_REVISION
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
cd "$WORKDIR"
mkdir -p models env_logs

[ -x env-pplx/bin/python ] || conda create -y -q -p "$WORKDIR/env-pplx" -c conda-forge --override-channels python=3.12 pip
conda activate "$WORKDIR/env-pplx"
export PIP_CACHE_DIR="$WORKDIR/.pip-cache" HF_HOME="$WORKDIR/.hf"

# torch with sm_120 kernels: cu130 wheels (driver 590 / CUDA 13.1), else cu128
python -m pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130 \
  || python -m pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > env_logs/pplx-torch.txt
python -m pip install -q -c env_logs/pplx-torch.txt "transformers==5.17.0" "safetensors==0.8.0" "pillow==12.3.0" \
  "huggingface-hub==1.31.0" hf_xet numpy scikit-learn
# arm F training: LoRA implementation at env/'s versions (arm C's), as env-valen
python -m pip install -q -c env_logs/pplx-torch.txt "peft==0.21.2" "accelerate==1.15.0"
# GatedDeltaNet fast kernels (optional: transformers falls back to its torch path, same math, slower)
if ! python -m pip install -q -c env_logs/pplx-torch.txt flash-linear-attention > env_logs/fla_pplx.log 2>&1; then
  echo "WARN flash-linear-attention did not install (env_logs/fla_pplx.log): torch fallback"
fi
if ! python -m pip install -q -c env_logs/pplx-torch.txt --no-build-isolation causal-conv1d \
     > env_logs/causal_conv1d_pplx.log 2>&1; then
  echo "WARN causal-conv1d did not install (env_logs/causal_conv1d_pplx.log): torch fallback"
fi
python -m pip freeze > env_logs/pip_freeze_pplx.txt

if [ ! -f models/pplx-decider-flash-v1.3/model.safetensors.index.json ]; then
  hf download perplexity-ai/pplx-decider-flash-v1.3 --revision "$PPLX_REVISION" \
    --local-dir models/pplx-decider-flash-v1.3 --max-workers 4
fi
echo "$PPLX_REVISION" > models/pplx-decider-flash-v1.3/REVISION

CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch_list", torch.cuda.get_arch_list(), "transformers", transformers.__version__)
for m in ("fla", "causal_conv1d"):
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
from transformers.masking_utils import create_recurrent_attention_mask  # used by pplx_decider/model.py
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
print("ENV_PPLX_OK")
EOF
