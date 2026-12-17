"""Score Valen-Decision-1.5-9B (arm E: zero-shot or + LoRA adapter) on decks; save every row's option logits.

Valen is not a OneJev model. It is Qwen3.5-9B with its own decision head (a 2-layer Mixer over pooled
context / instruction / candidate / decision-position states, FP32), loaded with trust_remote_code at a
pinned revision. Read in code (revision VALEN_REVISION, files modeling_valen.py, runtime_model.py,
heads.py, compiler.py, block_attention.py, responses.py), and used here exactly as shipped:
  * prompt: Valen's own Compiler, `shared_state` execution (the checkpoint's recorded qwen_execution).
    The state is one user turn holding the images ("Image-1: <image> ..." as the baseline's bare prompt
    numbers them); the question turn is "Question 1 / Task: choice / Question: <stem> / Candidates:"
    with one "<key>: <option text>" line per option; the assistant turn is "Question 1 Decision:".
    Keys are the letters A, B, ... in shown order (Valen's choice candidates need a key and a
    description; FLARE writes its options as lettered lines, so "A: Benign" is the natural form);
  * mask: the checkpoint's recorded `bbox_blocks` attention (state bidirectional and blind to the
    suffix; the decision block bidirectional and sees the state; GatedDeltaNet layers stay causal);
  * readout: the Mixer head's one logit per candidate; softmax over candidates = Valen's
    responses.answer at temperature 1. Raw logits are saved; T is fitted on valpub (decision_vlm.metrics).
Images: first 4 per row (deck already), capped with the baseline's 768² PIL cap (decision_vlm.patches.capped_size)
before Valen's processor sees them, as every other arm. The only change to Valen's runtime is that
the Compiler is handed these PIL images instead of file paths (PILCompiler below); everything after
apply_chat_template is Valen's code.

Output schema = decision_vlm.score's, so decision_vlm.metrics runs unchanged.

  python -m decision_vlm.score_valen --model $VALEN --deck valpub=$DATA/valpub_cls.jsonl --out_dir <run>/preds \
      [--adapter <run>/adapter] [--blank] [--limit N]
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

VALEN_REVISION = "5a512117ebc0f2b69f311becfcf47cdef8abf568"  # Valen-Team/Valen-Decision-1.5-9B main, 2026-11-12
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
EXPECTED_MASK = "bbox_blocks"


def runtime(model_dir):
    """Valen's own Compiler and collate function, from the snapshot's remote code."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    Compiler = get_class_from_dynamic_module("compiler.Compiler", model_dir)
    collate = get_class_from_dynamic_module("batching.collate_branches", model_dir)

    class PILCompiler(Compiler):
        """Valen's Compiler, fed PIL images (already capped) instead of paths. Same message layout
        the processor's chat template expands; no other method is overridden."""

        def _messages(self, state):
            for m in state["messages"]:
                for item in m["content"]:
                    if item["type"] == "text" and any(t in item["text"] for t in self.tokenizer.all_special_tokens):
                        raise ValueError("Reserved tokenizer control token in state")
            return state["messages"], [{"path": p, "sha256": None, "type": "image_url"} for p in state["paths"]]

    return PILCompiler, collate


def make_compiler(model_dir, processor, config):
    PILCompiler, _ = runtime(model_dir)
    if config.qwen_execution != "shared_state":
        raise SystemExit(f"expected shared_state execution, got {config.qwen_execution!r}")
    return PILCompiler(processor, "/", config.valen_max_length, config.valen_media_kwargs, execution="shared_state")


def request(row, names, images):
    """One FLARE row -> Valen compiler record. `names`: option texts in the order shown."""
    content = []
    for i, im in enumerate(images):
        content.append({"type": "text", "text": ("\n" if i else "") + f"Image-{i + 1}: "})
        content.append({"type": "image", "image": im})
    q = {"type": "choice", "instructions": row["question"]["instructions"],
         "criteria": {LETTERS[j]: n for j, n in enumerate(names)}}
    return {"request": {"state": {"messages": [{"role": "user", "content": content}],
                                  "paths": [m["path"] for m in row["media"]]},
                        "questions": {"q": q}}}


def compile_row(compiler, row, names, blank=False):
    state = compiler.compile(request(row, names, images_for(row, blank)))
    if len(state.questions) != 1 or len(state.questions[0].keys) != len(names):
        raise SystemExit(f"{row['id']}: compiled {len(state.questions)} questions / wrong candidate count")
    return state


def forward_states(model, collate, states, device):
    """Valen's forward_state_batch, with gradients allowed: one padded backbone pass for all rows,
    then each row's head readout. Returns a list of [K] logit tensors (fp32)."""
    import torch

    branches = [s.questions[0].branches[0] for s in states]
    pad = getattr(model.backbone.config.text_config, "pad_token_id", None) or 0
    inputs = {k: v.to(device) for k, v in collate(branches, pad).items()}
    hidden = model._hidden(inputs, branches)
    return [model.score_features(model._state_features(hidden[r:r + 1], s)[0]).float() for r, s in enumerate(states)]


def load_model(model_dir, device):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to(device)
    if model.full_attention_mask != EXPECTED_MASK:
        raise SystemExit(f"expected Valen's recorded {EXPECTED_MASK} mask, got {model.full_attention_mask!r}")
    if model.backbone_autocast_dtype is not None:
        raise SystemExit("unexpected backbone autocast in this checkpoint")
    if next(model.head.parameters()).dtype != torch.float32:
        raise SystemExit("decision head is not fp32")
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local snapshot of Valen-Decision-1.5-9B at VALEN_REVISION")
    ap.add_argument("--deck", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from decision_vlm.train_valen (optional)")
    ap.add_argument("--blank", action="store_true", help="blank-image control: gray images, same sizes")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import transformers
    from transformers import AutoProcessor

    torch.manual_seed(1337)
    model = load_model(a.model, a.device)
    if a.adapter:
        saved = json.loads((Path(a.adapter) / "readout.json").read_text())
        if saved.get("revision") != VALEN_REVISION or saved.get("readout") != "valen_mixer":
            raise SystemExit(f"adapter was trained with {saved}, not revision={VALEN_REVISION} valen_mixer")
        from peft import PeftModel

        PeftModel.from_pretrained(model, a.adapter, is_trainable=False)  # LoRA injected into `model` in place
    model.eval()
    processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    compiler = make_compiler(a.model, processor, model.config)
    _, collate = runtime(a.model)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "revision": VALEN_REVISION, "mask": model.full_attention_mask,
            "execution": model.config.qwen_execution, "head": dict(model.config.valen_head),
            "image_max_pixels": IMAGE_MAX_PIXELS, "valen_media_kwargs": model.config.valen_media_kwargs,
            "blank": a.blank, "adapter": a.adapter, "dtype": "bfloat16 backbone, fp32 head", "seed": 1337,
            "torch": torch.__version__, "transformers": transformers.__version__}
    shown = False
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = load_rows(path, a.limit or None)
        t0 = time.perf_counter()
        with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            pend, longest = [], 0

            def flush():
                with torch.inference_mode():
                    logits = forward_states(model, collate, [s for _, s in pend], a.device)
                for (r, _), z in zip(pend, logits):
                    labels = list(r["question"]["criteria"])
                    if z.numel() != len(labels) or not torch.isfinite(z).all():
                        raise SystemExit(f"{r['id']}: bad logits {z}")
                    gold_name = next(iter(r["target"]))
                    f.write(json.dumps({"id": r["id"], "dataset": r["meta"]["dataset"], "labels": labels,
                                        "answers": [r["meta"]["answers"][l] for l in labels],
                                        "logits": [round(float(x), 4) for x in z],
                                        "gold": labels.index(gold_name),
                                        "gold_answer": r["meta"]["gold_answer"]}, ensure_ascii=False) + "\n")

            for i, r in enumerate(rows):
                st = compile_row(compiler, r, list(r["question"]["criteria"]), a.blank)  # frozen order
                if not shown:  # the exact token sequence of the first row, for the record
                    text = processor.tokenizer.decode(st.inputs["input_ids"][0])
                    text = re.sub(r"((<[^<>\s]+>))\1{3,}", lambda m: f"{m.group(1)}x{len(m.group(0)) // len(m.group(1))}", text)
                    (out_dir / "first_prompt.txt").write_text(text, encoding="utf-8")
                    shown = True
                n = st.compute_tokens
                if pend and (max(longest, n) * (len(pend) + 1) > a.batch_tokens or len(pend) + 1 > a.max_rows):
                    flush()
                    pend, longest = [], 0
                pend.append((r, st))
                longest = max(longest, n)
                if (i + 1) % 200 == 0:
                    print(f"{name}: {i + 1}/{len(rows)}", flush=True)
            if pend:
                flush()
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
