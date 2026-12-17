"""Score pplx-decider-flash-v1.3 (zero-shot) on decks; save every row's option logits.

pplx-decider-flash-v1.3 (Perplexity, Apache-2.0) is Qwen3.5-4B distilled from their 27B decider, with a linear
readout over 255 answer codes. It is not a OneJev model. We use Perplexity's own shipped runtime, unmodified
(checkpoint `source/src/pplx_decider`, revision PPLX_REVISION; model.py and protocol.py read 14 Nov):
  * prompt (protocol v4, `separate` mode = their evaluated computation): system prompt, then the images, then
    "State:\\n<state>" and <|fim_middle|>; then "Question:\\n<instructions>\\nOptions:\\nA: <opt>\\nB: ..." and the
    <|fim_suffix|> readout marker. Instructions = the FLARE stem; options = the deck's option texts in shown order
    (criteria {text: None}, so the model sees "A: <text>"). State = "" (FLARE's context is the images only;
    the protocol has no per-image labels, so the baseline's "Image-i:" markers are not reproduced);
  * mask: full-attention layers noncausal over the whole sequence, GatedDeltaNet layers causal (their hook);
  * readout: `Decider.logits()` = the readout head at the marker, valid options only, before the shipped
    temperature (1.33). Raw logits are saved; T is fitted on valpub (decision_vlm.metrics), as every arm.
Images: first 4 per row (deck already), capped with the baseline's 768² PIL cap (decision_vlm.score_d1.images_for) and handed to
the Decider as PIL images, as every other arm. Their processor would allow 1.6 MP; capped images are below that
and keep their size (images under 65,536 px are upscaled by their processor's minimum, as shipped).

Output schema = decision_vlm.score's, so decision_vlm.metrics runs unchanged.

  python -m decision_vlm.score_pplx --model $PPLX --deck valpub=$DATA/valpub_cls.jsonl --out_dir <run>/preds [--blank] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from decision_vlm.patches import IMAGE_MAX_PIXELS
from decision_vlm.score_d1 import images_for, load_rows

PPLX_REVISION = "d06fb3f2d97e0a52325a0d463c450cf0338f44fe"  # perplexity-ai/pplx-decider-flash-v1.3 main, 2026-11-10


def runtime(model_dir):
    """Perplexity's package from the checkpoint's own source tree."""
    src = str(Path(model_dir) / "source" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import pplx_decider
    from pplx_decider import protocol

    return pplx_decider, protocol


def request(row, blank=False):
    """One FLARE row -> one Decider request (one choice question, options in the deck's frozen order)."""
    names = list(row["question"]["criteria"])
    return {"state": "",
            "questions": {"q": {"type": "choice", "instructions": row["question"]["instructions"],
                                "criteria": {n: None for n in names}}},
            "images": images_for(row, blank)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local snapshot of pplx-decider-flash-v1.3 at PPLX_REVISION")
    ap.add_argument("--deck", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--blank", action="store_true", help="blank-image control: gray images, same sizes")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from decision_vlm.train_pplx (optional)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=64, help="rows handed to Decider.logits per call")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import transformers

    rev = (Path(a.model) / "REVISION").read_text().strip()
    if rev != PPLX_REVISION:
        raise SystemExit(f"snapshot revision {rev} != {PPLX_REVISION}")
    torch.manual_seed(1337)
    pplx_decider, protocol = runtime(a.model)
    decider = pplx_decider.Decider.from_pretrained(a.model, device=a.device, fast=False, mode="separate",
                                                   batch_tokens=a.batch_tokens, locate=False)
    if decider.mode != "separate" or decider.fast is not None:
        raise SystemExit("expected the reference path in separate mode")
    if a.adapter:
        saved = json.loads((Path(a.adapter) / "readout.json").read_text())
        if saved.get("revision") != PPLX_REVISION or saved.get("readout") != "pplx_linear":
            raise SystemExit(f"adapter was trained with {saved}, not revision={PPLX_REVISION} pplx_linear")
        from peft import PeftModel

        PeftModel.from_pretrained(decider.backbone, a.adapter, is_trainable=False)  # LoRA injected in place
        decider.backbone.eval()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "revision": PPLX_REVISION, "runtime": "pplx_decider.Decider (reference path)",
            "mode": decider.mode, "mask": "noncausal_full_attention (linear-attention layers causal)",
            "shipped_temperature": decider.temperature, "processor_max_pixels": decider.max_pixels,
            "image_max_pixels": IMAGE_MAX_PIXELS, "blank": a.blank, "adapter": a.adapter, "dtype": str(next(decider.backbone.parameters()).dtype),
            "seed": 1337, "torch": torch.__version__, "transformers": transformers.__version__}
    shown = False
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = load_rows(path, a.limit or None)
        t0 = time.perf_counter()
        with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            for s in range(0, len(rows), a.chunk):
                part = rows[s:s + a.chunk]
                reqs = [request(r, a.blank) for r in part]
                if not shown:  # the exact token sequence of the first row, for the record
                    enc = decider.encoder.plan(reqs[0], decider.max_length, "separate")[0]
                    text = decider.processor.tokenizer.decode(enc.input_ids.tolist())
                    text = re.sub(r"((<[^<>\s]+>))\1{3,}", lambda m: f"{m.group(1)}x{len(m.group(0)) // len(m.group(1))}", text)
                    (out_dir / "first_prompt.txt").write_text(text, encoding="utf-8")
                    shown = True
                outs = decider.logits(reqs)
                for r, o in zip(part, outs):
                    z = torch.tensor(o["q"], dtype=torch.float32)
                    labels = list(r["question"]["criteria"])
                    if z.numel() != len(labels) or not torch.isfinite(z).all():
                        raise SystemExit(f"{r['id']}: bad logits {z}")
                    gold_name = next(iter(r["target"]))
                    f.write(json.dumps({"id": r["id"], "dataset": r["meta"]["dataset"], "labels": labels,
                                        "answers": [r["meta"]["answers"][l] for l in labels],
                                        "logits": [round(float(x), 4) for x in z],
                                        "gold": labels.index(gold_name),
                                        "gold_answer": r["meta"]["gold_answer"]}, ensure_ascii=False) + "\n")
                print(f"{name}: {min(s + a.chunk, len(rows))}/{len(rows)}", flush=True)
        dt = time.perf_counter() - t0
        meta[f"{name}_rows"] = len(rows)
        meta[f"{name}_seconds"] = round(dt, 1)
        print(f"{name}: {len(rows)} rows in {dt:.0f}s ({len(rows) / max(dt, 1e-9):.2f} rows/s)", flush=True)
    meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    (out_dir / "score_meta.json").write_text(json.dumps(meta, indent=1))
    print("SCORE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
