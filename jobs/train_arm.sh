#!/usr/bin/env bash
# Train arm B or C (1 epoch, decision recipe), then score validation-public only and compute metrics.
# The holdout is NOT touched here; that is final_eval.sh, once per finished arm.
#   bash jobs/train_arm.sh <B|C> <lr> <seed> <gpu> [max_steps]
#   e.g. nohup bash jobs/train_arm.sh C 1e-4 1337 4 > logs/dvlm_C_lr1e-4_s1337.log 2>&1 &
# max_steps > 0 = smoke run (run id gets a _smoke suffix).
# EPOCHS=<n> (env, default 1): epochs; n != 1 adds _ep<n> to the run id (round 2: EPOCHS=3).
# SUBSET=<tag> (env): train on $DATA/train_cls_<tag>.jsonl (decision_vlm/subset.py), adds _<tag> (sweep, 18 Nov).
# LORA_R=<r> (env, default 32): LoRA rank, alpha = 2r as C; r != 32 adds _r<r>.
set -euo pipefail
ARM=$1 LR=$2 SEED=$3 GPU=$4 MAX_STEPS=${5:-0}
EPOCHS=${EPOCHS:-1} SUBSET=${SUBSET:-} LORA_R=${LORA_R:-32}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env/activate.sh"
export CUDA_VISIBLE_DEVICES="$GPU"
TRAIN=$DATA/train_cls${SUBSET:+_$SUBSET}.jsonl
case $ARM in
  B) MODEL=$QWEN35;   ATTN=causal ;;      # Qwen's native mask
  C) MODEL=$ELEPHANT; ATTN=noncausal ;;   # elephant-1's native (block-bidirectional) mask
  B4) MODEL=$QWEN35_4B; ATTN=causal ;;    # plain Qwen3.5-4B, B's recipe: the control for arm F (pplx-flash 4B)
  *) echo "arm must be B, C or B4"; exit 2 ;;
esac
RUN=dvlm_${ARM}_lr${LR}_s${SEED}
[ "$EPOCHS" = "1" ] || RUN=${RUN}_ep${EPOCHS}
[ -z "$SUBSET" ] || RUN=${RUN}_${SUBSET}
[ "$LORA_R" = "32" ] || RUN=${RUN}_r${LORA_R}
[ -f "$TRAIN" ] || { echo "no train deck $TRAIN"; exit 2; }
[ "$MAX_STEPS" = "0" ] || RUN=${RUN}_smoke${MAX_STEPS}
OUT=$WORKDIR/runs/$RUN
[ ! -e "$OUT/adapter" ] || { echo "$OUT/adapter exists; refusing to overwrite"; exit 2; }
mkdir -p "$OUT"
git -C "$WORKDIR/OneJev" rev-parse HEAD > "$OUT/onejev_commit.txt"
git -C "$HERE/.." rev-parse HEAD > "$OUT/code_version.txt" 2>/dev/null || true
md5sum "$TRAIN" "$DATA"/valpub_cls.jsonl > "$OUT/deck_md5.txt"
echo "run $RUN arm $ARM model $MODEL attention $ATTN lr $LR epochs $EPOCHS train $TRAIN lora_r $LORA_R seed $SEED gpu $GPU host $(hostname) start $(date -Is)"

# Every sft.py default that matters is pinned here.
python -m decision_vlm.train \
  --model "$MODEL" --train "$TRAIN" --multimodal \
  --name "$RUN" --runs-dir "$WORKDIR/runs" --device cuda:0 --dtype bfloat16 \
  --attention $ATTN --readout slot_lm \
  --lr "$LR" --epochs "$EPOCHS" --warmup-frac 0.03 --weight-decay 0.0 --max-grad-norm 1.0 \
  --lora-r "$LORA_R" --lora-alpha $((2 * LORA_R)) --lora-dropout 0.05 \
  --brier-weight 1.0 --augment --pad-options 0 \
  --max-len 16384 --batch-tokens 16384 --max-rows 8 --accum-rows 8 \
  --seed "$SEED" --log-every 20 --save-every 1000 --max-steps "$MAX_STEPS"

python -m decision_vlm.score --model "$MODEL" --adapter "$OUT/adapter" --attention $ATTN \
  --deck valpub="$DATA/valpub_cls.jsonl" --out_dir "$OUT/preds" $( [ "$MAX_STEPS" = "0" ] || echo --limit 64 )
python -m decision_vlm.metrics --preds_dir "$OUT/preds" --priors "$DATA/priors.json" --out "$OUT/metrics_valpub.json"
echo "TRAIN_ARM_DONE $RUN $(date -Is)"
