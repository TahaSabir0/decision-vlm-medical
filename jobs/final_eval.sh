#!/usr/bin/env bash
# Holdout evaluation of a FINISHED, SELECTED run (once per arm). Scores holdout + valpub (valpub again so
# T and tau are selected from the same preds dir), then metrics.
#   bash jobs/final_eval.sh <run_id> <gpu>
set -euo pipefail
RUN=$1 GPU=$2
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/$RUN
ARM=$(echo "$RUN" | sed -E 's/^dvlm_(B4|B|C)_.*/\1/')
case $ARM in B) MODEL=$QWEN35; ATTN=causal ;; C) MODEL=$ELEPHANT; ATTN=noncausal ;; B4) MODEL=$QWEN35_4B; ATTN=causal ;; *) exit 2 ;; esac
case $RUN in *_smoke*) echo "smoke runs never touch the holdout"; exit 2 ;; esac
[ ! -e "$OUT/final/holdout.preds.jsonl" ] || { echo "holdout already scored for $RUN; refusing (touch once)"; exit 2; }
md5sum "$DATA"/holdout_cls.jsonl >> "$OUT/deck_md5.txt"
python -m decision_vlm.score --model "$MODEL" --adapter "$OUT/adapter" --attention $ATTN \
  --deck valpub="$DATA/valpub_cls.jsonl" --deck holdout="$DATA/holdout_cls.jsonl" --out_dir "$OUT/final"
python -m decision_vlm.metrics --preds_dir "$OUT/final" --priors "$DATA/priors.json" --out "$OUT/metrics_final.json"
echo "FINAL_EVAL_DONE $RUN $(date -Is)"
