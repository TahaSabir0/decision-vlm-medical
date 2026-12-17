"""Train arm E: Valen-Decision-1.5-9B + LoRA with arm C's decision recipe, on Valen's own prompt, mask and head.

Valen is not a OneJev model, so this re-implements OneJev train.sft's recipe exactly as decision_vlm.train_d1 does
(read in code, `81ce62f`): CE + brier_weight * Brier over the K options, mean over rows, micro-batches
weighted by their share of the step's rows; option order shuffled per (seed, epoch, row) with
seed*1000003 + epoch*1000033 + i; length-sorted micro-batches (<= batch_tokens padded tokens, <= max_rows
rows) shuffled with seed + epoch and accumulated to >= accum_rows rows per step; AdamW (0.9, 0.95),
eps 1e-8, cosine with warmup_frac warmup, grad clip; LoRA weights fp32 on a bf16 base, no autocast;
torch.manual_seed(seed) before get_peft_model.
LoRA targets = C's rule (OneJev linear_projection_modules): every nn.Linear of the language model whose
name contains "proj" (attention, GatedDeltaNet and MLP projections); the vision tower, Valen's decision
head and its grounding head get no LoRA and stay frozen (C's readout, the LM head, is frozen too).
Valen-specific (decision_vlm.score_valen): Valen's Compiler, `bbox_blocks` mask, Mixer-head logits as the option
scores (softmax over candidates = Valen's own readout). Option keys A, B, ... follow the shown order.

  python -m decision_vlm.train_valen --model $VALEN --train $DATA/train_cls.jsonl --out <run> --lr 1e-4 --epochs 3 ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from decision_vlm.score_valen import VALEN_REVISION, compile_row, forward_states, load_model, make_compiler, runtime
from decision_vlm.score_d1 import load_rows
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


def lora_targets(model):
    """C's rule on Valen's module tree: Linear, inside backbone.language_model, 'proj' in the leaf name."""
    import torch

    keep, skipped = [], []
    for name, module in model.named_modules():
        if type(module) is not torch.nn.Linear or not name.startswith("backbone.language_model."):
            continue
        (keep if "proj" in name.rsplit(".", 1)[-1] else skipped).append(name)
    return keep, skipped


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, get_cosine_schedule_with_warmup

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.jsonl", "a", encoding="utf-8")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)

    model = load_model(a.model, device)
    processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    compiler = make_compiler(a.model, processor, model.config)
    _, collate = runtime(a.model)

    targets, skipped = lora_targets(model)
    kinds = sorted({n.split(".")[-1] for n in targets})
    torch.manual_seed(a.seed)
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      target_modules=targets)
    peft_model = get_peft_model(model, lcfg)  # injects LoRA into `model`'s modules in place; base frozen
    for prm in peft_model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
    params = [p for p in peft_model.parameters() if p.requires_grad]
    if any(p.requires_grad for p in model.head.parameters()) or (
            model.grounding is not None and any(p.requires_grad for p in model.grounding.parameters())):
        raise SystemExit("Valen's heads must stay frozen")
    n_train = sum(p.numel() for p in params)
    print(f"LoRA: {len(targets)} modules, kinds {kinds}, {n_train:,} trainable params; "
          f"Linear without 'proj' (no LoRA): {len(skipped)}", flush=True)
    if a.grad_ckpt:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rows = load_rows(a.train)

    def shown_names(i, epoch):
        names = list(rows[i]["question"]["criteria"])
        order = list(range(len(names)))
        random.Random(a.seed * 1000003 + epoch * 1000033 + i).shuffle(order)
        shown = [names[j] for j in order]
        return shown, shown.index(next(iter(rows[i]["target"])))

    t0 = time.perf_counter()
    cache = Path(a.train).with_suffix(".valen_lengths.json")  # written by decision_vlm.check_valen; order-independent
    key = {"revision": VALEN_REVISION, "rows": len(rows), "ids": [rows[0]["id"], rows[-1]["id"]]}
    got = json.loads(cache.read_text()) if cache.exists() else {}
    if got.get("key") == key:
        lengths = got["lengths"]
    else:
        lengths = [compile_row(compiler, r, list(r["question"]["criteria"])).compute_tokens for r in rows]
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
    meta = {"model": a.model, "revision": VALEN_REVISION, "args": vars(a), "lora_modules": len(targets),
            "lora_kinds": kinds, "linear_without_proj": skipped, "trainable_params": n_train,
            "steps_per_epoch": len(steps0), "total_steps": total, "warmup": warmup, "rows": len(rows),
            "usable": len(usable), "mask": model.full_attention_mask, "head": dict(model.config.valen_head),
            "head_frozen": True, "torch": torch.__version__, "transformers": transformers.__version__}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(steps0)} steps/epoch, {total} total, {warmup} warmup", flush=True)

    def forward(idx, epoch):
        states, golds, ks = [], [], []
        for i in idx:
            shown, gold = shown_names(i, epoch)
            states.append(compile_row(compiler, rows[i], shown))
            golds.append(gold)
            ks.append(len(shown))
        logits = forward_states(model, collate, states, device)
        kmax = max(ks)
        sel = torch.full((len(idx), kmax), -1e4, device=device)
        for r, z in enumerate(logits):
            sel[r, :ks[r]] = z
        valid = torch.arange(kmax, device=device)[None, :] < torch.tensor(ks, device=device)[:, None]
        tgt = torch.zeros((len(idx), kmax), device=device)
        tgt[torch.arange(len(idx)), torch.tensor(golds)] = 1.0
        return sel, valid, tgt

    def slot_loss(sel, valid, tgt):  # OneJev train.sft.slot_loss (as decision_vlm.train_d1)
        sel = sel.masked_fill(~valid, -1e4)
        logp = torch.where(valid, torch.log_softmax(sel, dim=-1), torch.zeros_like(sel))
        ce = -(tgt * logp).sum(-1)
        probs = torch.where(valid, torch.softmax(sel, dim=-1), torch.zeros_like(sel))
        brier = ((probs - tgt) ** 2).sum(-1)
        return (ce + a.brier_weight * brier).mean(), ce.mean(), brier.mean(), probs

    model.train()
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
    (out / "adapter" / "readout.json").write_text(json.dumps({"mask": model.full_attention_mask, "readout": "valen_mixer",
                                                              "head_frozen": True, "revision": VALEN_REVISION}))
    print(f"TRAIN_VALEN_OK {step} steps in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
