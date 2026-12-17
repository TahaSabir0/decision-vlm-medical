#!/usr/bin/env bash
# pplx-decider-flash-v1.3 zero-shot probe: valpub cls (selection surface) + dev-select cls (the surface of the 7 Nov
# elephant / Qwen probe, the d1 and Valen probes), plus the blank-image control on both. Holdout NOT scored.
#   bash jobs/pplx_zeroshot.sh <gpu> [limit]
set -euo pipefail
GPU=$1 LIMIT=${2:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate_pplx.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/dvlm_pplxflash_zs$( [ "$LIMIT" = "0" ] || echo _limit$LIMIT )
mkdir -p "$OUT"
git -C "$HERE/.." rev-parse HEAD > "$OUT/code_version.txt" 2>/dev/null || true
L=$( [ "$LIMIT" = "0" ] || echo --limit $LIMIT )
DECKS="--deck valpub=$DATA/valpub_cls.jsonl --deck devselect=$DATA/devselect_cls.jsonl"
python -m decision_vlm.score_pplx --model "$PPLX" $DECKS --out_dir "$OUT/pplx" $L
python -m decision_vlm.score_pplx --model "$PPLX" $DECKS --out_dir "$OUT/pplx_blank" --blank $L
for c in pplx pplx_blank; do
  python -m decision_vlm.metrics --preds_dir "$OUT/$c" --priors "$DATA/priors.json" --out "$OUT/$c/metrics.json"
done
echo "PPLX_ZS_DONE $(date -Is)"
