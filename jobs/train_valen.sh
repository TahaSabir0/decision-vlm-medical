#!/usr/bin/env bash
# Train arm E (Valen-Decision-1.5-9B + LoRA, arm C's selected recipe), then score validation-public only and
# compute metrics. The holdout is NOT touched here: final_eval_valen.sh, once per arm.
#   bash jobs/train_valen.sh <lr> <seed> <gpu> [max_steps]     EPOCHS=<n> (default 3 = C's selected run)
#                                                                  GRAD_CKPT=<0|1> (default 1 = C: OneJev sft.py turns it on
#                                                                  by default, C's args.json "gradient_checkpointing": true)
# max_steps > 0 = smoke run (run id gets a _smoke suffix; valpub limited to 64 rows).
set -euo pipefail
LR=$1 SEED=$2 GPU=$3 MAX_STEPS=${4:-0}
EPOCHS=${EPOCHS:-3} GRAD_CKPT=${GRAD_CKPT:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate_valen.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
RUN=dvlm_E_lr${LR}_s${SEED}_ep${EPOCHS}
[ "$MAX_STEPS" = "0" ] || RUN=${RUN}_smoke${MAX_STEPS}
OUT=$WORKDIR/runs/$RUN
[ ! -e "$OUT/adapter" ] || { echo "$OUT/adapter exists; refusing to overwrite"; exit 2; }
mkdir -p "$OUT"
git -C "$HERE/.." rev-parse HEAD > "$OUT/code_version.txt" 2>/dev/null || true
cat "$VALEN/REVISION" > "$OUT/valen_revision.txt"
md5sum "$DATA"/train_cls.jsonl "$DATA"/valpub_cls.jsonl > "$OUT/deck_md5.txt"
echo "run $RUN model $VALEN lr $LR epochs $EPOCHS seed $SEED grad_ckpt $GRAD_CKPT gpu $GPU host $(hostname) start $(date -Is)"

# arm C's recipe (jobs/train_arm.sh), every value pinned
python -m decision_vlm.train_valen \
  --model "$VALEN" --train "$DATA/train_cls.jsonl" --out "$OUT" --device cuda:0 \
  --lr "$LR" --epochs "$EPOCHS" --warmup-frac 0.03 --weight-decay 0.0 --max-grad-norm 1.0 \
  --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --brier-weight 1.0 \
  --max-len 16384 --batch-tokens 16384 --max-rows 8 --accum-rows 8 \
  --seed "$SEED" --grad-ckpt "$GRAD_CKPT" --log-every 20 --max-steps "$MAX_STEPS"

python -m decision_vlm.score_valen --model "$VALEN" --adapter "$OUT/adapter" \
  --deck valpub="$DATA/valpub_cls.jsonl" --out_dir "$OUT/preds" $( [ "$MAX_STEPS" = "0" ] || echo --limit 64 )
python -m decision_vlm.metrics --preds_dir "$OUT/preds" --priors "$DATA/priors.json" --out "$OUT/metrics_valpub.json"
echo "TRAIN_VALEN_DONE $RUN $(date -Is)"
