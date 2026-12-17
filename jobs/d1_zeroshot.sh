#!/usr/bin/env bash
# d1-2B zero-shot (arm D gate): valpub cls (selection surface) + dev-select cls (same surface as the
# 7 Nov elephant / Qwen probe), plus the blank-image control on both. Holdout is NOT scored here.
#   bash jobs/d1_zeroshot.sh <gpu> [limit]
set -euo pipefail
GPU=$1 LIMIT=${2:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate_d1.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/dvlm_D_d1zs$( [ "$LIMIT" = "0" ] || echo _limit$LIMIT )
mkdir -p "$OUT"
L=$( [ "$LIMIT" = "0" ] || echo --limit $LIMIT )
DECKS="--deck valpub=$DATA/valpub_cls.jsonl --deck devselect=$DATA/devselect_cls.jsonl"
python -m decision_vlm.score_d1 --model "$D1" $DECKS --out_dir "$OUT/d1" $L
python -m decision_vlm.score_d1 --model "$D1" $DECKS --out_dir "$OUT/d1_blank" --blank $L
# metrics: pure python + FLARE scorer, CPU; valpub selects T for the other decks (as every arm)
for c in d1 d1_blank; do
  python -m decision_vlm.metrics --preds_dir "$OUT/$c" --priors "$DATA/priors.json" --out "$OUT/$c/metrics.json"
done
echo "D1_ZS_DONE $(date -Is)"
