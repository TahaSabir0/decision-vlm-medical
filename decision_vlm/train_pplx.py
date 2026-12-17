"""Train arm F: pplx-decider-flash-v1.3 (Qwen3.5-4B) + LoRA with arm C's decision recipe, on Perplexity's own prompt,
mask and readout.

Recipe = decision_vlm.train_valen / decision_vlm.train_d1 (OneJev train.sft `81ce62f`, read in code): CE + brier_weight * Brier over the K
options, mean over rows, micro-batches weighted by their share of the step's rows; option order shuffled per
(seed, epoch, row) with seed*1000003 + epoch*1000033 + i; length-sorted micro-batches (<= batch_tokens padded tokens,
<= max_rows rows) shuffled with seed + epoch and accumulated to >= accum_rows rows per step; AdamW (0.9, 0.95), eps 1e-8,
cosine with warmup_frac warmup, grad clip; LoRA weights fp32 on a bf16 base, no autocast; torch.manual_seed(seed)
before get_peft_model.
LoRA targets = C's rule: every nn.Linear of the language model whose leaf name contains "proj" (attention,
GatedDeltaNet and MLP projections); the vision tower and Perplexity's readout get no LoRA and stay frozen (C's readout,
the LM head, is frozen too; Perplexity's own distillation also kept the readout frozen, decision_config.json).
pplx-specific (decision_vlm.score_pplx): Perplexity's Encoder (protocol v4, `separate` layout: one sequence per row), their
noncausal full-attention hook (installed by Decider), readout = linear head at the <|fim_suffix|> marker over the
row's K answer codes, raw logits (no temperature), as `Decider.reference_logits` without inference_mode.

  python -m decision_vlm.train_pplx --model $PPLX --train $DATA/train_cls.jsonl --out <run> --lr 1e-4 --epochs 3 ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from decision_vlm.score_d1 import images_for, load_rows
from decision_vlm.score_pplx import PPLX_REVISION, runtime
from decision_vlm.train_d1 import length_bucket_batches, plan_steps


def parse(argv):
    p = argparse.ArgumentParser()
    for name, typ in [("--model", str), ("--train", str), ("--out", str), ("--lr", float), ("--epochs", int),
                      ("--warmup-frac", float), ("--weight-decay", float), ("--max-grad-norm", float),
                      ("--lora-r", int), ("--lora-alpha", int), ("--lora-dropout", float),
                      ("--brier-weight", float), ("--max-len", int), ("--batch-tokens", int),
                      ("--max-rows", int), ("--accum-rows", int), ("--seed", int), ("--grad-ckpt", int)]:
        p.add_argument(name, type=typ, required=True)
    p.add_argument("--max-steps", type=int, default=0, help="> 0: smoke run")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def row_request(row, names, blank=False):
    """One FLARE row -> Decider request with the options in the given (shown) order (as decision_vlm.score_pplx.request)."""
    return {"state": "",
            "questions": {"q": {"type": "choice", "instructions": row["question"]["instructions"],
                                "criteria": {n: None for n in names}}},
            "images": images_for(row, blank)}


def encode(decider, row, names):
    plan = decider.encoder.plan(row_request(row, names), None, "separate")
    if len(plan) != 1 or len(plan[0].keys) != 1 or plan[0].counts[0] != len(names):
        raise SystemExit(f"{row['id']}: expected one sequence with one {len(names)}-option question")
    return plan[0]


def forward_logits(decider, encs, device):
    """Decider.reference_logits with gradients: one left-padded batch, readout at each row's marker.
    Returns [rows, max K] logits (fp32) and the per-row K."""
    import torch
    from pplx_decider.protocol import left_pad

    inputs = {k: v.to(device) for k, v in left_pad(encs, decider.encoder.pad_id).items()}
    hidden = decider.backbone(**inputs, use_cache=False).last_hidden_state
    width = inputs["input_ids"].shape[1]
    cols = torch.tensor([width - e.length + int(e.markers[0]) for e in encs], device=device)
    z = decider.readout(hidden[torch.arange(len(encs), device=device), cols]).float()
    return z, [e.counts[0] for e in encs]


def lora_targets(backbone):
    """C's rule on the Qwen3_5Model tree: Linear inside language_model, 'proj' in the leaf name."""
    import torch

    keep, skipped = [], []
    for name, module in backbone.named_modules():
        if type(module) is not torch.nn.Linear or not name.startswith("language_model."):
            continue
        (keep if "proj" in name.rsplit(".", 1)[-1] else skipped).append(name)
    return keep, skipped


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.jsonl", "a", encoding="utf-8")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    if (Path(a.model) / "REVISION").read_text().strip() != PPLX_REVISION:
        raise SystemExit("snapshot revision mismatch")

    pplx_decider, _ = runtime(a.model)
    decider = pplx_decider.Decider.from_pretrained(a.model, device=a.device, fast=False, mode="separate", locate=False)
    backbone = decider.backbone
    if device.type == "cuda" and next(backbone.parameters()).dtype != torch.bfloat16:
        raise SystemExit("expected a bf16 backbone")

    targets, skipped = lora_targets(backbone)
    kinds = sorted({n.split(".")[-1] for n in targets})
    torch.manual_seed(a.seed)
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      target_modules=targets)
    peft_model = get_peft_model(backbone, lcfg)  # injects LoRA into `backbone`'s modules in place; base frozen
    for prm in peft_model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
    params = [p for p in peft_model.parameters() if p.requires_grad]
    if any(p.requires_grad for p in decider.readout.parameters()):
        raise SystemExit("Perplexity's readout must stay frozen")
    n_train = sum(p.numel() for p in params)
    print(f"LoRA: {len(targets)} modules, kinds {kinds}, {n_train:,} trainable params; "
          f"Linear without 'proj' (no LoRA): {len(skipped)}", flush=True)
    if a.grad_ckpt:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rows = load_rows(a.train)

    def shown_names(i, epoch):
        names = list(rows[i]["question"]["criteria"])
        order = list(range(len(names)))
        random.Random(a.seed * 1000003 + epoch * 1000033 + i).shuffle(order)
        shown = [names[j] for j in order]
        return shown, shown.index(next(iter(rows[i]["target"])))

    t0 = time.perf_counter()
    cache = Path(a.train).with_suffix(".pplx_lengths.json")  # written by decision_vlm.check_pplx --train; order-independent
    key = {"revision": PPLX_REVISION, "rows": len(rows), "ids": [rows[0]["id"], rows[-1]["id"]]}
    got = json.loads(cache.read_text()) if cache.exists() else {}
    if got.get("key") == key:
        lengths = got["lengths"]
    else:
        lengths = [encode(decider, r, list(r["question"]["criteria"])).length for r in rows]
        cache.write_text(json.dumps({"key": key, "lengths": lengths}))
    usable = [i for i in range(len(rows)) if lengths[i] <= a.max_len]
    print(f"lengths: {len(rows)} rows, max {max(lengths)}, mean {sum(lengths) / len(lengths):.0f}, "
          f"{len(rows) - len(usable)} over max-len, {time.perf_counter() - t0:.0f}s", flush=True)

    def plan(epoch):
        sub = [lengths[i] for i in usable]
        b = length_bucket_batches(sub, a.batch_tokens, a.max_rows, shuffle_seed=a.seed + epoch)
        return plan_steps([[usable[j] for j in bb] for bb in b], a.accum_rows)

    steps0 = plan(0)
    total = len(steps0) * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warmup = max(1, int(round(a.warmup_frac * total)))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95), eps=1e-8)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=max(total, 1))
    meta = {"model": a.model, "revision": PPLX_REVISION, "args": vars(a), "lora_modules": len(targets),
            "lora_kinds": kinds, "linear_without_proj": skipped, "trainable_params": n_train,
            "steps_per_epoch": len(steps0), "total_steps": total, "warmup": warmup, "rows": len(rows),
            "usable": len(usable), "mask": "noncausal_full_attention (linear-attention layers causal)",
            "readout": "pplx linear readout at <|fim_suffix|>, frozen", "layout": "separate",
            "torch": torch.__version__, "transformers": transformers.__version__}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(steps0)} steps/epoch, {total} total, {warmup} warmup", flush=True)

    def forward(idx, epoch):
        encs, golds = [], []
        for i in idx:
            shown, gold = shown_names(i, epoch)
            encs.append(encode(decider, rows[i], shown))
            golds.append(gold)
        z, ks = forward_logits(decider, encs, device)
        kmax = max(ks)
        sel = z[:, :kmax]
        valid = torch.arange(kmax, device=device)[None, :] < torch.tensor(ks, device=device)[:, None]
        tgt = torch.zeros((len(idx), kmax), device=device)
        tgt[torch.arange(len(idx)), torch.tensor(golds)] = 1.0
        return sel, valid, tgt

    def slot_loss(sel, valid, tgt):  # OneJev train.sft.slot_loss (as decision_vlm.train_d1 / decision_vlm.train_valen)
        sel = sel.masked_fill(~valid, -1e4)
        logp = torch.where(valid, torch.log_softmax(sel, dim=-1), torch.zeros_like(sel))
        ce = -(tgt * logp).sum(-1)
        probs = torch.where(valid, torch.softmax(sel, dim=-1), torch.zeros_like(sel))
        brier = ((probs - tgt) ** 2).sum(-1)
        return (ce + a.brier_weight * brier).mean(), ce.mean(), brier.mean(), probs

    backbone.train()
    step, t_start = 0, time.perf_counter()
    win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0, "rows": 0}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(a.epochs):
        for mbs in (steps0 if epoch == 0 else plan(epoch)):
            if a.max_steps and step >= a.max_steps:
                break
            n_rows = sum(len(b) for b in mbs)
            agg = torch.zeros(4, dtype=torch.float64, device=device)
            for b in mbs:
                sel, valid, tgt = forward(b, epoch)
                loss, ce, brier, probs = slot_loss(sel, valid, tgt)
                w = len(b) / n_rows
                (loss * w).backward()
                with torch.no_grad():
                    correct = (probs.argmax(-1) == tgt.argmax(-1)).float().sum()
                    agg += torch.stack([loss.detach() * w, ce.detach() * w, brier.detach() * w, correct]).double()
            gnorm = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            ag = agg.tolist()
            for k, v in zip(("loss", "ce", "brier"), ag[:3]):
                win[k] += v
            win["acc"] += ag[3] / n_rows
            win["n"] += 1
            win["rows"] += n_rows
            if step % a.log_every == 0 or step == total:
                el = time.perf_counter() - t_start
                rec = {"step": step, "epoch": epoch, **{k: win[k] / win["n"] for k in ("loss", "ce", "brier", "acc")},
                       "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0], "rows_per_step": win["rows"] / win["n"],
                       "elapsed_s": round(el), "eta_s": round(el / step * (total - step)),
                       "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"step {step}/{total} ep {epoch} loss {rec['loss']:.4f} ce {rec['ce']:.4f} brier {rec['brier']:.4f} "
                      f"acc {rec['acc']:.3f} gnorm {rec['grad_norm']:.3f} lr {rec['lr']:.2e} "
                      f"peak {rec['peak_gb']}GB eta {rec['eta_s'] / 60:.0f}min", flush=True)
                win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0, "rows": 0}
    peft_model.save_pretrained(str(out / "adapter"))
    (out / "adapter" / "readout.json").write_text(json.dumps({"readout": "pplx_linear", "readout_frozen": True,
                                                              "layout": "separate", "revision": PPLX_REVISION}))
    print(f"TRAIN_PPLX_OK {step} steps in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
