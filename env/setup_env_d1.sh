#!/usr/bin/env bash
# Build the d1-2B env (arm D candidate) on the training machine. CPU + network only; no GPU is used.
# Separate from env/ (OneJev pins an older transformers; d1 needs >= 5.19 and its own remote code).
#   bash env/setup_env_d1.sh            (from $WORKDIR, your working directory)
set -euo pipefail
WORKDIR=${WORKDIR:-$PWD}
D1_REVISION=652f920e544ea37f81e4b0ce89b81d4ed0da90b1   # = decision_vlm/score_d1.py D1_REVISION
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
cd "$WORKDIR"
mkdir -p models env_logs

[ -x env-d1/bin/python ] || conda create -y -q -p "$WORKDIR/env-d1" -c conda-forge --override-channels python=3.11 pip
conda activate "$WORKDIR/env-d1"
export PIP_CACHE_DIR="$WORKDIR/.pip-cache" HF_HOME="$WORKDIR/.hf"

# torch for sm_120 (Blackwell), as env/; transformers at the version d1's config records
python -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -q "transformers==5.19.0" "huggingface_hub" hf_xet pillow numpy scikit-learn
python -m pip install -q "peft==0.21.2" "accelerate==1.15.0"   # = env/ (arm C's LoRA implementation)
python -m pip freeze > env_logs/pip_freeze_d1.txt

if [ ! -f models/d1-2B/model.safetensors ]; then
  hf download LiquidAI/d1-2B --revision "$D1_REVISION" --local-dir models/d1-2B --max-workers 4
fi
echo "$D1_REVISION" > models/d1-2B/REVISION

# CPU load + one text-only decision: the runtime imports, the readout works, nothing on GPU
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python - <<'EOF'
import torch, transformers
from transformers import AutoModel
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)
m = AutoModel.from_pretrained("models/d1-2B", trust_remote_code=True, dtype=torch.float32)
e = m.engine
print("attention", e.attention, "set_size", e.set_size, "codes", e.tokenizer.d1_codes, "max_pixels", e.max_pixels,
      "T", e.calibration.default if e.calibration else None)
out = m.system_one("The patient has a fever of 39.5 C.", {"q": {"type": "choice", "instructions": "Temperature?",
                   "criteria": {"normal": None, "fever": None}}})
print(out["answers"]["q"])
print("ENV_D1_OK")
EOF
