#!/usr/bin/env bash
# A': the generative baseline's three LoRA adapters (arm A, read only) scored as decision models on valpub + holdout.
# Runs in the generative baseline's env, used as is (nothing installed there).
#   bash jobs/aprime.sh <gpu> [seed ...]
set -euo pipefail
GPU=$1; shift
SEEDS=${*:-1337 2026 42}
HERE=$(cd "$(dirname "$0")" && pwd)
WORKDIR=${WORKDIR:-$PWD}
export CUDA_VISIBLE_DEVICES="$GPU"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${BASELINE_ENV:?conda env of the generative baseline}"
export PYTHONPATH="$(cd "$HERE/.." && pwd)" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for s in $SEEDS; do
  ADP=$BASELINE_RUNS/gen_cls_s$s
  OUT=$WORKDIR/runs/dvlm_Aprime_s$s
  [ ! -e "$OUT/preds/holdout.preds.jsonl" ] || { echo "skip $OUT (exists)"; continue; }
  mkdir -p "$OUT"
  python -m decision_vlm.score_aprime --adapter "$ADP" --deck valpub="$WORKDIR/data/valpub_cls.jsonl" \
    --deck holdout="$WORKDIR/data/holdout_cls.jsonl" --out_dir "$OUT/preds"
done
# metrics in this project's env (the baseline env is only used for inference)
source "$HERE/../env/activate.sh"
for s in $SEEDS; do
  python -m decision_vlm.metrics --preds_dir "$WORKDIR/runs/dvlm_Aprime_s$s/preds" --priors "$DATA/priors.json" \
    --out "$WORKDIR/runs/dvlm_Aprime_s$s/metrics_final.json"
done
echo "APRIME_DONE $(date -Is)"
