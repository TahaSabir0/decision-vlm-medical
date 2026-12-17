#!/usr/bin/env bash
# Zero-shot multi-label (no adapter), packed layout: elephant-1 (arm C's start) or pplx-flash (arm F's start).
#   bash jobs/ml_zeroshot.sh <C|F> <gpu> [limit_cases]   limit > 0 = smoke (valpub prefix, 3 cases checked
#   against the per-question path). Default decks: valpub (chestdr) + devselect (both datasets; inside A's training
#   pool, probe only).
set -euo pipefail
ARM=$1 GPU=$2 LIMIT=${3:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
case $ARM in C) source "$HERE/../env/activate.sh"; MODEL=$ELEPHANT ;; F) source "$HERE/../env/activate_pplx.sh"; MODEL=$PPLX ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$GPU"
RUN=dvlm_${ARM}ml_zs
[ "$LIMIT" = "0" ] || RUN=${RUN}_smoke${LIMIT}
OUT=$WORKDIR/runs/$RUN
mkdir -p "$OUT"
git -C "$HERE/.." rev-parse HEAD > "$OUT/code_version.txt" 2>/dev/null || true
if [ "$LIMIT" = "0" ]; then ARGS="--deck valpub=$DATA/valpub_ml.jsonl --deck devselect=$DATA/devselect_ml.jsonl --check 5"
else ARGS="--deck valpub=$DATA/valpub_ml.jsonl --limit-cases $LIMIT --check 3"; fi
echo "run $RUN arm $ARM gpu $GPU host $(hostname) start $(date -Is)"
python -m decision_vlm.score_ml --arm "$ARM" --model "$MODEL" $ARGS --out_dir "$OUT/preds"
python -m decision_vlm.metrics_ml --preds_dir "$OUT/preds" --out "$OUT/metrics_ml.json"
echo "ML_ZEROSHOT_DONE $RUN $(date -Is)"
