#!/usr/bin/env bash
# Build the Valen-Decision-1.5-9B env (arm E) on the training machine. CPU + network only; no GPU is used.
# Separate from env/ (OneJev pins an older transformers) and env-d1 (5.19): Valen's config records 5.14.1.
#   bash env/setup_env_valen.sh            (from $WORKDIR, your working directory)
set -euo pipefail
WORKDIR=${WORKDIR:-$PWD}
VALEN_REVISION=5a512117ebc0f2b69f311becfcf47cdef8abf568   # = decision_vlm/score_valen.py VALEN_REVISION
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
cd "$WORKDIR"
mkdir -p models env_logs

[ -x env-valen/bin/python ] || conda create -y -q -p "$WORKDIR/env-valen" -c conda-forge --override-channels python=3.11 pip
conda activate "$WORKDIR/env-valen"
export PIP_CACHE_DIR="$WORKDIR/.pip-cache" HF_HOME="$WORKDIR/.hf"

# torch for sm_120 (Blackwell), as env/ and env-d1; transformers at the version Valen's config records
python -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > env_logs/valen-torch.txt
python -m pip install -q -c env_logs/valen-torch.txt "transformers==5.14.1" "huggingface_hub" hf_xet pillow numpy \
  scikit-learn av "peft==0.21.2" "accelerate==1.15.0"   # peft/accelerate = env/ (arm C's LoRA implementation)
# GatedDeltaNet kernels at env/'s exact versions (arm C's env: same torch 2.8.0 / triton 3.4, proven on these
# GPUs). Unpinned, pip took fla 0.6.0, whose Gluon import needs a newer triton and fails on GPU (13 Nov 01:29).
grep -iE '^(flash-linear-attention|fla-core)==' env_logs/pip_freeze.txt > env_logs/valen-fla.txt
[ -s env_logs/valen-fla.txt ] || { echo "no fla pins in env_logs/pip_freeze.txt (arm C's env)"; exit 2; }
cat env_logs/valen-fla.txt
python -m pip install -q -c env_logs/valen-torch.txt -r env_logs/valen-fla.txt
if ! python -m pip install -q -c env_logs/valen-torch.txt --no-build-isolation causal-conv1d \
     > env_logs/causal_conv1d_valen.log 2>&1; then
  echo "WARN causal-conv1d did not install (see env_logs/causal_conv1d_valen.log): transformers falls back to torch"
fi
python -m pip freeze > env_logs/pip_freeze_valen.txt

if [ ! -f models/Valen-Decision-1.5-9B/model.safetensors.index.json ]; then
  hf download Valen-Team/Valen-Decision-1.5-9B --revision "$VALEN_REVISION" \
    --local-dir models/Valen-Decision-1.5-9B --max-workers 4
fi
echo "$VALEN_REVISION" > models/Valen-Decision-1.5-9B/REVISION

CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python - <<'EOF'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "peft", peft.__version__)
for m in ("fla", "causal_conv1d"):
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
from transformers import AutoConfig, AutoProcessor
d = "models/Valen-Decision-1.5-9B"
c = AutoConfig.from_pretrained(d, trust_remote_code=True)
p = AutoProcessor.from_pretrained(d, trust_remote_code=True)
print("mask", c.valen_full_attention_mask, "execution", c.qwen_execution, "head", c.valen_head, "max_len", c.valen_max_length)
print("ENV_VALEN_OK")
EOF
