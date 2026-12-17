#!/usr/bin/env bash
# Holdout evaluation of a FINISHED arm-F run (once per arm), as final_eval_valen.sh: scores holdout + valpub
# (valpub again so T is selected from the same preds dir), then metrics.
#   bash jobs/final_eval_pplx.sh <run_id> <gpu>
set -euo pipefail
RUN=$1 GPU=$2
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate_pplx.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/$RUN
case $RUN in dvlm_F_*) ;; *) echo "not an arm-F run: $RUN"; exit 2 ;; esac
case $RUN in *_smoke*) echo "smoke runs never touch the holdout"; exit 2 ;; esac
[ -e "$OUT/adapter/readout.json" ] || { echo "no adapter in $OUT"; exit 2; }
[ ! -e "$OUT/final/holdout.preds.jsonl" ] || { echo "holdout already scored for $RUN; refusing (touch once)"; exit 2; }
md5sum "$DATA"/holdout_cls.jsonl >> "$OUT/deck_md5.txt"
python -m decision_vlm.score_pplx --model "$PPLX" --adapter "$OUT/adapter" \
  --deck valpub="$DATA/valpub_cls.jsonl" --deck holdout="$DATA/holdout_cls.jsonl" --out_dir "$OUT/final"
python -m decision_vlm.metrics --preds_dir "$OUT/final" --priors "$DATA/priors.json" --out "$OUT/metrics_final.json"
echo "FINAL_EVAL_DONE $RUN $(date -Is)"
