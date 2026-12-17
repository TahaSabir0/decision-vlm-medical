"""Score LiquidAI d1-2B (zero-shot, arm D candidate) on decks; save every row's option logits.

d1 is not a OneJev model, so this does not go through train.sft. It uses d1's own runtime
(`trust_remote_code`, pinned revision) and its native prompt and mask, as C uses elephant's:
  * request = (state None, [Choice(stem, {option name: None})], images): the images head the user
    turn, then the stem, `Options:` with codes A, B, ... (d1 assigns them in criteria order, as our
    frozen rendering), "Reply with the option code only."; ChatML, `<think></think>` lead;
  * mask: the checkpoint's recorded `set` attention (full-attention layers read state + question
    both ways, conv / sliding layers stay causal);
  * readout: log-softmax over the vocabulary at the answer slot, each option's best single-token form
    (code or " code"), softmax over the options. d1's shipped temperature (calibration.json,
    T = 1.337) is switched off: we save raw scores and fit T on valpub like every other arm.
Images: first 4 per row (deck already), capped with the baseline's 768² PIL cap (decision_vlm.patches.capped_size)
before d1 sees them; d1's own cap (1,638,400 px) then does nothing.

Output schema = decision_vlm.score's, so decision_vlm.metrics runs unchanged. "logits" here are the log option
probabilities at T = 1 (softmax-equivalent to the restricted logits).

  python -m decision_vlm.score_d1 --model $WORKDIR/models/d1-2B \
      --deck valpub=$WORKDIR/data/valpub_cls.jsonl --out_dir <run>/preds [--blank] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from decision_vlm.patches import IMAGE_MAX_PIXELS, capped_size

D1_REVISION = "652f920e544ea37f81e4b0ce89b81d4ed0da90b1"  # LiquidAI/d1-2B main, 2026-11-03


def load_rows(path, limit=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows[:limit] if limit else rows


def install_head(slots_mod, mode: str) -> None:
    """`bf16`: d1 as shipped (the LM head projects the answer-slot hidden states in bf16; option
    scores are quantised, ~1/16, and can tie). `fp32`: the same tied weights, projected in fp32
    (a frozen fp32 copy of the head, ~1 GB). Only the answer slots are projected either way."""
    if mode == "bf16":
        return
    import torch
    import torch.nn.functional as F

    orig = slots_mod.output_head
    cache = {}

    def output_head(model):
        head = orig(model)
        key = id(head)
        if key not in cache:
            w = head.weight.detach().float()
            b = None if getattr(head, "bias", None) is None else head.bias.detach().float()
            cache[key] = lambda x: F.linear(x.float(), w, b)
        return cache[key]

    slots_mod.output_head = output_head
    del torch


def images_for(row, blank: bool):
    from PIL import Image

    out = []
    for m in row["media"]:
        if m["type"] != "image":
            raise ValueError("Study rows carry images only")
        with Image.open(m["path"]) as im:
            im = im.convert("RGB")
            w, h = capped_size(*im.size)
            if (w, h) != im.size:
                im = im.resize((w, h))  # PIL default resample, as the baseline's cap_pixels
            out.append(Image.new("RGB", (w, h), (128, 128, 128)) if blank else im)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local snapshot of LiquidAI/d1-2B at D1_REVISION")
    ap.add_argument("--deck", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--blank", action="store_true", help="blank-image control: gray images, same sizes")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from decision_vlm.train_d1 (optional)")
    ap.add_argument("--head", choices=["bf16", "fp32"], default="bf16",
                    help="LM-head precision at the answer slot (bf16 = as shipped; the 8 Nov zero-shot run)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=32, help="requests per engine.run call")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import transformers
    from transformers import AutoModel

    torch.manual_seed(1337)
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16).to(a.device)
    if a.adapter:
        saved = json.loads((Path(a.adapter) / "readout.json").read_text())
        if saved.get("head") != a.head or saved.get("revision") != D1_REVISION:
            raise SystemExit(f"adapter was trained with {saved}, not head={a.head} revision={D1_REVISION}")
        from peft import PeftModel

        PeftModel.from_pretrained(model, a.adapter, is_trainable=False)  # LoRA injected into `model` in place
    engine = model.engine                     # SystemOne: tokenizer, recorded mask / codes / set size
    install_head(sys.modules[type(engine).__module__.rsplit(".", 1)[0] + ".slots"], a.head)
    shipped_t = engine.calibration.default if engine.calibration else None
    engine.calibration = None                 # raw scores; T is fitted on valpub (decision_vlm.metrics)
    if engine.attention != "set":
        raise SystemExit(f"expected d1's recorded `set` attention, got {engine.attention!r}")
    prompt_mod = __import__(type(engine).__module__.rsplit(".", 1)[0] + ".prompt", fromlist=["Choice"])
    Choice = prompt_mod.Choice

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "revision": D1_REVISION, "attention": engine.attention, "set_size": engine.set_size,
            "codes_scheme": engine.tokenizer.d1_codes, "d1_max_pixels": engine.max_pixels,
            "image_max_pixels": IMAGE_MAX_PIXELS, "blank": a.blank, "shipped_temperature_off": shipped_t,
            "adapter": a.adapter, "head": a.head,
            "dtype": "bfloat16", "seed": 1337, "torch": torch.__version__, "transformers": transformers.__version__}
    shown = False
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = load_rows(path, a.limit or None)
        t0 = time.perf_counter()
        with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            for s in range(0, len(rows), a.chunk):
                part = rows[s:s + a.chunk]
                reqs = []
                for r in part:
                    q = Choice(r["question"]["instructions"], {n: None for n in r["question"]["criteria"]})
                    reqs.append((None, [q], images_for(r, a.blank)))
                if not shown:  # the exact token sequence of the first row (media markup included), for the record
                    ids = engine._sequences([reqs[0]])[0][2]  # what engine.run feeds the model
                    text = engine.tokenizer.decode(ids)
                    text = re.sub(r"((<[^<>\s]+>))\1{3,}", lambda m: f"{m.group(1)}x{len(m.group(0)) // len(m.group(1))}", text)
                    (out_dir / "first_prompt.txt").write_text(text, encoding="utf-8")
                    shown = True
                results = engine.run(reqs)
                for r, (probs, _n_tokens) in zip(part, results):
                    p = probs[0]
                    labels = list(r["question"]["criteria"])
                    if len(p) != len(labels):
                        raise SystemExit(f"{r['id']}: {len(p)} probabilities for {len(labels)} options")
                    gold_name = next(iter(r["target"]))
                    f.write(json.dumps({"id": r["id"], "dataset": r["meta"]["dataset"], "labels": labels,
                                        "answers": [r["meta"]["answers"][l] for l in labels],
                                        "logits": [round(math.log(max(x, 1e-30)), 4) for x in p],
                                        "gold": labels.index(gold_name),
                                        "gold_answer": r["meta"]["gold_answer"]}, ensure_ascii=False) + "\n")
                print(f"{name}: {min(s + a.chunk, len(rows))}/{len(rows)}", flush=True)
        dt = time.perf_counter() - t0
        meta[f"{name}_rows"] = len(rows)
        meta[f"{name}_seconds"] = round(dt, 1)
        print(f"{name}: {len(rows)} rows in {dt:.0f}s ({len(rows) / max(dt, 1e-9):.2f} rows/s)", flush=True)
    meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out_dir / "score_meta.json").write_text(json.dumps(meta, indent=1))
    print("SCORE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
