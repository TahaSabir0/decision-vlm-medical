#!/usr/bin/env bash
# Zero-shot probe on dev-select cls (1,162 rows, 10 datasets; inside A's training pool but unseen by both
# zero-shot models). Decision readout, frozen rendering. Five configurations:
#   elephant-1 noncausal (native), elephant-1 causal (mask check), Qwen3.5-9B causal,
#   + blank-image control for elephant-1 noncausal and Qwen3.5-9B.
#   bash jobs/probe.sh <gpu> [limit]
set -euo pipefail
GPU=$1 LIMIT=${2:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
OUT=$WORKDIR/runs/dvlm_probe_zs$( [ "$LIMIT" = "0" ] || echo _limit$LIMIT )
mkdir -p "$OUT"
D=devselect="$DATA/devselect_cls.jsonl"
L=$( [ "$LIMIT" = "0" ] || echo --limit $LIMIT )
python -m decision_vlm.score --model "$ELEPHANT" --attention noncausal --deck "$D" --out_dir "$OUT/elephant_noncausal" $L
python -m decision_vlm.score --model "$ELEPHANT" --attention causal    --deck "$D" --out_dir "$OUT/elephant_causal" $L
python -m decision_vlm.score --model "$QWEN35"   --attention causal    --deck "$D" --out_dir "$OUT/qwen_causal" $L
python -m decision_vlm.score --model "$ELEPHANT" --attention noncausal --deck "$D" --out_dir "$OUT/elephant_noncausal_blank" --blank $L
python -m decision_vlm.score --model "$QWEN35"   --attention causal    --deck "$D" --out_dir "$OUT/qwen_causal_blank" --blank $L
for c in elephant_noncausal elephant_causal qwen_causal elephant_noncausal_blank qwen_causal_blank; do
  python -m decision_vlm.metrics --preds_dir "$OUT/$c" --priors "$DATA/priors.json" --out "$OUT/$c/metrics.json" --select none
done
echo "PROBE_DONE $(date -Is)"
