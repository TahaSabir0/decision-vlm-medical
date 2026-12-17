#!/usr/bin/env bash
# Multi-label arm C or F on the packed layout (decision_vlm.train_ml: one sequence per case, label questions as branches),
# then score validation-public (chestdr only) and compute multi-label metrics. Holdout NOT touched here: final_eval_ml.sh, once per finished arm.
#   bash jobs/train_ml.sh <C|B4|F> <lr> <seed> <gpu> [max_steps]     EPOCHS=<n> (default 1)
# max_steps > 0 = smoke run (_smoke suffix; valpub limited to the first 20 cases, 3 of them checked against the
# per-question path).
set -euo pipefail
ARM=$1 LR=$2 SEED=$3 GPU=$4 MAX_STEPS=${5:-0}
EPOCHS=${EPOCHS:-1} GRAD_CKPT=${GRAD_CKPT:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
case $ARM in
  C) source "$HERE/../env/activate.sh"; MODEL=$ELEPHANT ;;
  B4) source "$HERE/../env/activate.sh"; MODEL=$QWEN35_4B ;;   # plain Qwen3.5-4B, causal: F's control
  F) source "$HERE/../env/activate_pplx.sh"; MODEL=$PPLX ;;
  *) echo "arm must be C, B4 or F"; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$GPU"
RUN=dvlm_${ARM}ml_lr${LR}_s${SEED}_ep${EPOCHS}
[ "$MAX_STEPS" = "0" ] || RUN=${RUN}_smoke${MAX_STEPS}
OUT=$WORKDIR/runs/$RUN
[ ! -e "$OUT/adapter" ] || { echo "$OUT/adapter exists; refusing to overwrite"; exit 2; }
mkdir -p "$OUT"
git -C "$HERE/.." rev-parse HEAD > "$OUT/code_version.txt" 2>/dev/null || true
md5sum "$DATA"/train_ml.jsonl "$DATA"/valpub_ml.jsonl > "$OUT/deck_md5.txt"
if [ "$ARM" != F ]; then git -C "$WORKDIR/OneJev" rev-parse HEAD > "$OUT/onejev_commit.txt"; else cat "$PPLX/REVISION" > "$OUT/pplx_revision.txt"; fi
SMOKE=$( [ "$MAX_STEPS" = "0" ] || echo "--limit-cases 20 --check 3" )
echo "run $RUN arm $ARM model $MODEL lr $LR epochs $EPOCHS seed $SEED gpu $GPU host $(hostname) start $(date -Is)"

# arm C's recipe, every value pinned; unit of batching = a case (8 cases per step)
python -m decision_vlm.train_ml --arm "$ARM" \
  --model "$MODEL" --train "$DATA/train_ml.jsonl" --out "$OUT" --device cuda:0 \
  --lr "$LR" --epochs "$EPOCHS" --warmup-frac 0.03 --weight-decay 0.0 --max-grad-norm 1.0 \
  --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --brier-weight 1.0 \
  --max-len 16384 --batch-tokens 16384 --max-cases 8 --accum-cases 8 \
  --seed "$SEED" --grad-ckpt "$GRAD_CKPT" --log-every 20 --max-steps "$MAX_STEPS"

python -m decision_vlm.score_ml --arm "$ARM" --model "$MODEL" --adapter "$OUT/adapter" \
  --deck valpub="$DATA/valpub_ml.jsonl" --out_dir "$OUT/preds" $SMOKE
python -m decision_vlm.metrics_ml --preds_dir "$OUT/preds" --out "$OUT/metrics_ml_valpub.json"
echo "TRAIN_ML_DONE $RUN $(date -Is)"
