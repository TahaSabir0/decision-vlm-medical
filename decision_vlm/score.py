"""Score a decision model (zero-shot or base + LoRA adapter) on decks; save every row's slot logits.

Frozen production rendering (no option permutation), the same readout code as training
(train.sft.collect_mm -> train.common.batch_scores). Output: one JSONL per deck with, per row,
id, dataset, option names (in slot order), their answer strings, slot logits, gold index. Metrics
come later on CPU (decision_vlm.metrics), so nothing here makes a selection decision.

  python -m decision_vlm.score --model $WORKDIR/models/elephant-1 --attention noncausal \
      --deck holdout=$WORKDIR/data/holdout_cls.jsonl --out_dir <run>/preds [--adapter <run>/adapter] [--blank]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from decision_vlm import patches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base checkpoint (Qwen3.5-9B or elephant-1)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from decision_vlm.train (optional)")
    ap.add_argument("--attention", choices=["causal", "noncausal"], required=True)
    ap.add_argument("--deck", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--blank", action="store_true", help="blank-image control: gray images, same layout")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    patches.install(blank_images=a.blank)

    import torch

    from qev.readout import Readout, ReadoutConfig
    from train import common
    from train.sft import collect_mm

    bundle = common.load_bundle(a.model, device=a.device, dtype="bfloat16", multimodal=True)
    if a.adapter:
        saved = json.loads((Path(a.adapter) / "readout.json").read_text())
        if saved.get("attention", "causal") != a.attention or saved.get("readout", "slot_lm") != "slot_lm":
            raise SystemExit(f"adapter was trained with {saved}, not attention={a.attention} slot_lm")
    bundle.readout = Readout.attach(bundle.model, ReadoutConfig(attention=a.attention, readout="slot_lm"),
                                    slot_ids=bundle.slot_ids, device=torch.device(a.device))
    if a.adapter:
        from peft import PeftModel

        bundle.model = PeftModel.from_pretrained(bundle.model, a.adapter, is_trainable=False)
    bundle.model.eval()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "adapter": a.adapter, "attention": a.attention, "blank": a.blank,
            "image_max_pixels": patches.IMAGE_MAX_PIXELS, "torch": torch.__version__}
    import peft
    import transformers

    meta.update(transformers=transformers.__version__, peft=peft.__version__)
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = common.load_rows(path, limit=a.limit or None)
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scored = collect_mm(bundle, rows, a.max_len, a.batch_tokens, a.max_rows, a.device)
        if len(scored) != len(rows):
            raise SystemExit(f"{name}: scored {len(scored)} of {len(rows)} rows (some over --max-len?)")
        with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            for sc in sorted(scored, key=lambda s: s.idx):
                r = rows[sc.idx]
                f.write(json.dumps({"id": r["id"], "dataset": r["meta"]["dataset"], "labels": sc.labels,
                                    "answers": [r["meta"]["answers"][l] for l in sc.labels],
                                    "logits": [round(x, 4) for x in sc.logits],
                                    "gold": max(range(sc.k), key=sc.target.__getitem__),
                                    "gold_answer": r["meta"]["gold_answer"]}, ensure_ascii=False) + "\n")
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
