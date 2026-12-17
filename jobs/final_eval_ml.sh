#!/usr/bin/env bash
# Holdout evaluation of a FINISHED multi-label run (once per arm): scores valpub + holdout into <run>/final, then
# metrics (T and the secondary tau from valpub).
#   bash jobs/final_eval_ml.sh <run_id> <gpu>
set -euo pipefail
RUN=$1 GPU=$2
HERE=$(cd "$(dirname "$0")" && pwd)
case $RUN in
  dvlm_Cml_*) ARM=C; source "$HERE/../env/activate.sh"; MODEL=$ELEPHANT ;;
  dvlm_B4ml_*) ARM=B4; source "$HERE/../env/activate.sh"; MODEL=$QWEN35_4B ;;
  dvlm_Fml_*) ARM=F; source "$HERE/../env/activate_pplx.sh"; MODEL=$PPLX ;;
  *) echo "not a multi-label C/B4/F run: $RUN"; exit 2 ;;
esac
case $RUN in *_smoke*|*_zs*) echo "smoke / zero-shot runs never touch the holdout"; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/$RUN
[ -e "$OUT/adapter/packed_ml.json" ] || { echo "no adapter in $OUT"; exit 2; }
[ ! -e "$OUT/final/holdout.preds.jsonl" ] || { echo "holdout already scored for $RUN; refusing (touch once)"; exit 2; }
md5sum "$DATA"/holdout_ml.jsonl >> "$OUT/deck_md5.txt"
python -m decision_vlm.score_ml --arm "$ARM" --model "$MODEL" --adapter "$OUT/adapter" \
  --deck valpub="$DATA/valpub_ml.jsonl" --deck holdout="$DATA/holdout_ml.jsonl" --out_dir "$OUT/final"
python -m decision_vlm.metrics_ml --preds_dir "$OUT/final" --out "$OUT/metrics_ml_final.json"
echo "FINAL_EVAL_ML_DONE $RUN $(date -Is)"
