#!/usr/bin/env bash
# Download Qwen/Qwen3.5-4B (arm B4, the plain-Qwen control for arm F) at the revision pplx-decider-flash-v1.3 records
# as its base (decision_config.json "revision"). CPU + network only. Uses the arm-B/C env (env/) for the hf CLI.
#   bash env/get_qwen35_4b.sh            (from $WORKDIR, your working directory)
set -euo pipefail
WORKDIR=${WORKDIR:-$PWD}
QWEN4B_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
source "$(dirname "$0")/activate.sh"
export HF_HUB_OFFLINE=0
mkdir -p "$WORKDIR/models"
if [ ! -f "$WORKDIR/models/Qwen3.5-4B/model.safetensors.index.json" ]; then
  hf download Qwen/Qwen3.5-4B --revision "$QWEN4B_REVISION" --local-dir "$WORKDIR/models/Qwen3.5-4B" --max-workers 4
fi
echo "$QWEN4B_REVISION" > "$WORKDIR/models/Qwen3.5-4B/REVISION"
echo "QWEN35_4B_OK"
