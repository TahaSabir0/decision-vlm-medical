"""A' : arm A's trained generative adapters, read out as a decision model.

Same weights, prompt and image handling as A's own holdout eval (the baseline's own inference helpers,
imported read-only from $BASELINE_EVAL): 4-bit NF4 base + LoRA, bare prompt, 768² cap, thinking off. Instead
of generating, score each allowed answer string s by log p(s | prompt) (sum over its tokens) and keep
those scores as the row's "logits"; softmax over them is A's distribution over the options. For the nine
letter datasets every option is one token, so this is a softmax over the letter logits at the answer
position. CMMD class names can be several tokens ("Luminal A" / "Luminal B" share a prefix), so they
are scored as full sequences.

Runs in the baseline's env, used as is. $BASELINE_EVAL must provide baseline_eval.load_model (4-bit NF4 base +
PeftModel) and baseline_render.{IMAGE_MAX_PIXELS, chat_text, load_images}; the public FLARE26-Hexapus
evaluation/eval_adapter.py implements the same loading and prompt.

  python -m decision_vlm.score_aprime --adapter $BASELINE_RUNS/gen_cls_s1337 \
      --deck holdout=$WORKDIR/data/holdout_cls.jsonl --out_dir <run>/preds
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

BASELINE_EVAL = os.environ.get("BASELINE_EVAL", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="models/Qwen3.5-9B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--deck", action="append", required=True, help="NAME=PATH of an decision_vlm deck, repeatable")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not BASELINE_EVAL:
        raise SystemExit("set BASELINE_EVAL to the generative baseline's eval code")
    sys.path.insert(0, BASELINE_EVAL)

    import torch
    from baseline_eval import load_model  # 4-bit NF4 + PeftModel, exactly as A's eval
    from baseline_render import IMAGE_MAX_PIXELS, chat_text, load_images
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(a.base_model, local_files_only=True)
    tok = proc.tokenizer
    model = load_model(a.base_model, a.adapter)
    dev = next(model.parameters()).device

    def option_scores(inputs, answers):
        ids = [tok(s, add_special_tokens=False)["input_ids"] for s in answers]
        with torch.inference_mode():
            if all(len(t) == 1 for t in ids) and len({t[0] for t in ids}) == len(ids):
                out = model(**inputs, use_cache=False, logits_to_keep=1)
                lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
                return [float(lp[t[0]]) for t in ids]
            scores = []
            n = inputs["input_ids"].shape[1]
            for t in ids:
                ext = dict(inputs)
                add = torch.tensor([t], dtype=inputs["input_ids"].dtype, device=dev)
                for k, v in inputs.items():
                    if torch.is_tensor(v) and v.dim() == 2 and v.shape == inputs["input_ids"].shape:
                        fill = add if k == "input_ids" else (torch.ones_like(add) if k == "attention_mask"
                                                             else torch.zeros_like(add))
                        ext[k] = torch.cat([v, fill.to(v.dtype)], dim=1)
                out = model(**ext, use_cache=False)
                lp = torch.log_softmax(out.logits[0, n - 1: n - 1 + len(t)].float(), dim=-1)
                scores.append(float(sum(lp[i, tid] for i, tid in enumerate(t))))
            return scores

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"adapter": a.adapter, "base_model": a.base_model, "image_max_pixels": IMAGE_MAX_PIXELS,
            "baseline_eval": BASELINE_EVAL, "readout": "log p(answer string | bare prompt)"}
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        if a.limit:
            rows = rows[: a.limit]
        t0 = time.perf_counter()
        with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                paths = [m["path"] for m in r["media"]]
                text = chat_text(proc, r["meta"]["question"], len(paths), system=None)
                inputs = proc(text=[text], images=load_images(paths), return_tensors="pt").to(dev)
                labels = list(r["question"]["criteria"])
                answers = [r["meta"]["answers"][l] for l in labels]
                gold = labels.index(next(iter(r["target"])))
                f.write(json.dumps({"id": r["id"], "dataset": r["meta"]["dataset"], "labels": labels,
                                    "answers": answers, "logits": [round(x, 4) for x in option_scores(inputs, answers)],
                                    "gold": gold, "gold_answer": r["meta"]["gold_answer"]}, ensure_ascii=False) + "\n")
                if (i + 1) % 200 == 0:
                    print(f"{name}: {i + 1}/{len(rows)} ({(i + 1) / (time.perf_counter() - t0):.2f} rows/s)", flush=True)
        dt = time.perf_counter() - t0
        meta[f"{name}_rows"], meta[f"{name}_seconds"] = len(rows), round(dt, 1)
        print(f"{name}: {len(rows)} rows in {dt:.0f}s", flush=True)
    (out_dir / "score_meta.json").write_text(json.dumps(meta, indent=1))
    print("SCORE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
