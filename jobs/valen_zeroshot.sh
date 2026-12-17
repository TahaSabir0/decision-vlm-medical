#!/usr/bin/env bash
# Valen-Decision-1.5-9B zero-shot (arm E gate): valpub cls (selection surface) + dev-select cls (the surface of
# the 7 Nov elephant / Qwen probe and the d1 probe), plus the blank-image control on both. Holdout NOT scored.
#   bash jobs/valen_zeroshot.sh <gpu> [limit]
set -euo pipefail
GPU=$1 LIMIT=${2:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate_valen.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/dvlm_E_valenzs$( [ "$LIMIT" = "0" ] || echo _limit$LIMIT )
mkdir -p "$OUT"
git -C "$HERE/.." rev-parse HEAD > "$OUT/code_version.txt" 2>/dev/null || true
L=$( [ "$LIMIT" = "0" ] || echo --limit $LIMIT )
DECKS="--deck valpub=$DATA/valpub_cls.jsonl --deck devselect=$DATA/devselect_cls.jsonl"
python -m decision_vlm.score_valen --model "$VALEN" $DECKS --out_dir "$OUT/valen" $L
python -m decision_vlm.score_valen --model "$VALEN" $DECKS --out_dir "$OUT/valen_blank" --blank $L
for c in valen valen_blank; do
  python -m decision_vlm.metrics --preds_dir "$OUT/$c" --priors "$DATA/priors.json" --out "$OUT/$c/metrics.json"
done
echo "VALEN_ZS_DONE $(date -Is)"
