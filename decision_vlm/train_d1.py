"""Train arm D: LiquidAI d1-2B + LoRA with arm C's decision recipe, on d1's own prompt, mask and readout.

d1 is not a OneJev model, so this re-implements OneJev train.sft's recipe (read in code, `81ce62f`):
  * loss = CE + brier_weight * Brier over the K options (train.sft.slot_loss), mean over rows,
    each micro-batch weighted by its share of the step's rows;
  * option order shuffled per (seed, epoch, row), seed*1000003 + epoch*1000033 + i (render_example);
  * length-sorted micro-batches of <= batch_tokens padded tokens and <= max_rows rows, batch order
    shuffled with seed + epoch (length_bucket_batches); a step accumulates micro-batches until it
    holds >= accum_rows rows (plan_steps, one rank);
  * AdamW betas (0.9, 0.95), eps 1e-8, cosine with warmup_frac warmup, clip max_grad_norm;
  * LoRA (r, alpha, dropout, bias none) on every linear layer of the language model; LoRA weights
    fp32, base bf16, no autocast; torch.manual_seed(seed) before get_peft_model.
    C's rule (OneJev linear_projection_modules) keeps linears with "proj" in the name and skips the
    vision side. d1's MLPs are w1/w2/w3, so the name rule would drop them: we take every nn.Linear
    outside the vision tower, the multimodal projector and the LM head instead (same coverage as C).
d1-specific: rows are rendered and masked by d1's own runtime (SlotReader._sequences, `set`
attention), the readout is d1's (log-softmax over the vocabulary at the answer slot, each option's
best single-token form, softmax over options). The LM head is projected in fp32 (--head fp32) to
avoid bf16 ties. The engine is built with fuse_projections disabled (fusing freezes q/k/v, w1/w3).
Images: first 4 (deck), the baseline's 768² cap (decision_vlm.score_d1.images_for).

  python -m decision_vlm.train_d1 --model $D1 --train $DATA/train_cls.jsonl --out <run> --lr 1e-4 --epochs 3 ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from decision_vlm.score_d1 import D1_REVISION, images_for, install_head, load_rows


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--warmup-frac", type=float, required=True)
    p.add_argument("--weight-decay", type=float, required=True)
    p.add_argument("--max-grad-norm", type=float, required=True)
    p.add_argument("--lora-r", type=int, required=True)
    p.add_argument("--lora-alpha", type=int, required=True)
    p.add_argument("--lora-dropout", type=float, required=True)
    p.add_argument("--brier-weight", type=float, required=True)
    p.add_argument("--max-len", type=int, required=True)
    p.add_argument("--batch-tokens", type=int, required=True)
    p.add_argument("--max-rows", type=int, required=True)
    p.add_argument("--accum-rows", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--head", choices=["bf16", "fp32"], required=True)
    p.add_argument("--max-steps", type=int, default=0, help="> 0: smoke run")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def length_bucket_batches(lengths, batch_tokens, max_rows, shuffle_seed):
    """OneJev train.common.length_bucket_batches, verbatim logic."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur, cur_max = [], [], 0
    for i in order:
        width = max(cur_max, lengths[i])
        if cur and ((len(cur) + 1) * width > batch_tokens or len(cur) + 1 > max_rows):
            batches.append(cur)
            cur, cur_max = [i], lengths[i]
        else:
            cur.append(i)
            cur_max = width
    if cur:
        batches.append(cur)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(batches)
    return batches


def plan_steps(batches, accum_rows):
    """OneJev train.sft.plan_steps for one rank."""
    steps, cur, n = [], [], 0
    for b in batches:
        cur.append(b)
        n += len(b)
        if n >= max(accum_rows, 1):
            steps.append(cur)
            cur, n = [], 0
    if cur:
        steps.append(cur)
    return steps


def lm_linear_targets(model):
    import torch

    names = []
    for name, module in model.named_modules():
        if type(module) is not torch.nn.Linear:
            continue
        if any(part in name for part in ("vision_tower", "multi_modal_projector", "lm_head")):
            continue
        names.append(name)
    return names


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, get_cosine_schedule_with_warmup

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.jsonl", "a", encoding="utf-8")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)

    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16).to(device)
    model.fuse_projections = lambda: None      # the engine would fuse and freeze q/k/v, w1/w3
    engine = model.engine
    engine.calibration = None
    if engine.attention != "set":
        raise SystemExit(f"expected d1's recorded `set` attention, got {engine.attention!r}")
    pkg = type(engine).__module__.rsplit(".", 1)[0]
    prompt_mod = sys.modules[pkg + ".prompt"]
    slots_mod = sys.modules[pkg + ".slots"]
    install_head(slots_mod, a.head)
    Choice, readout_ids = prompt_mod.Choice, prompt_mod.readout_ids

    targets = lm_linear_targets(model)
    kinds = sorted({n.split(".")[-1] for n in targets})
    torch.manual_seed(a.seed)
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      target_modules=targets)
    peft_model = get_peft_model(model, lcfg)  # injects LoRA into `model`'s modules in place
    for prm in peft_model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
    params = [p for p in peft_model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    print(f"LoRA: {len(targets)} modules, kinds {kinds}, {n_train:,} trainable params", flush=True)

    rows = load_rows(a.train)

    def request(i, epoch, seed_on=True):
        r = rows[i]
        names = list(r["question"]["criteria"])
        order = list(range(len(names)))
        if seed_on:
            random.Random(a.seed * 1000003 + epoch * 1000033 + i).shuffle(order)
        shown = [names[j] for j in order]
        gold = shown.index(next(iter(r["target"])))
        return (None, [Choice(r["question"]["instructions"], {n: None for n in shown})], images_for(r, False)), gold, len(shown)

    t0 = time.perf_counter()
    cache = Path(a.train).with_suffix(".d1_lengths.json")   # option order does not change the token count
    key = {"revision": D1_REVISION, "rows": len(rows), "ids": [rows[0]["id"], rows[-1]["id"]]}
    got = json.loads(cache.read_text()) if cache.exists() else {}
    if got.get("key") == key:
        lengths = got["lengths"]
    else:
        lengths = [len(engine._sequences([request(i, 0, seed_on=False)[0]])[0][2]) for i in range(len(rows))]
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
    meta = {"model": a.model, "revision": D1_REVISION, "args": vars(a), "lora_modules": len(targets),
            "lora_kinds": kinds, "trainable_params": n_train, "steps_per_epoch": len(steps0), "total_steps": total,
            "warmup": warmup, "rows": len(rows), "usable": len(usable), "attention": engine.attention,
            "torch": torch.__version__, "transformers": transformers.__version__}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(steps0)} steps/epoch, {total} total, {warmup} warmup", flush=True)

    def forward(idx, epoch):
        reqs, golds, ks = zip(*(request(i, epoch) for i in idx))
        seqs = engine._sequences(list(reqs))
        batch = list(range(len(seqs)))
        ids, lens, media = engine._rows(seqs, batch)
        width = ids.shape[1]
        mask = (torch.arange(width, device=device) < torch.tensor(lens, device=device)[:, None]).long()
        state = torch.tensor([s[3] for s in seqs])
        question = torch.tensor([s[4] + [-1] * (width - len(s[4])) for s in seqs])
        last = torch.tensor([s[5][0][0] for s in seqs])
        res = slots_mod.slot_logits(model, ids, mask, last, state, question, torch.arange(len(seqs)),
                                    pointer=None, **engine._on_device(media))
        logz = torch.log_softmax(res.codes.float(), dim=-1)
        kmax = max(ks)
        sel = torch.full((len(idx), kmax), -1e4, device=device)
        for r, req in enumerate(reqs):
            for j, group in enumerate(readout_ids(engine.tokenizer, req[1][0])):
                sel[r, j] = logz[r, group].max()
        valid = torch.arange(kmax, device=device)[None, :] < torch.tensor(ks, device=device)[:, None]
        tgt = torch.zeros((len(idx), kmax), device=device)
        tgt[torch.arange(len(idx)), torch.tensor(golds)] = 1.0
        return sel, valid, tgt

    def slot_loss(sel, valid, tgt):  # OneJev train.sft.slot_loss
        sel = sel.masked_fill(~valid, -1e4)
        logp = torch.where(valid, torch.log_softmax(sel, dim=-1), torch.zeros_like(sel))
        ce = -(tgt * logp).sum(-1)
        probs = torch.where(valid, torch.softmax(sel, dim=-1), torch.zeros_like(sel))
        brier = ((probs - tgt) ** 2).sum(-1)
        return (ce + a.brier_weight * brier).mean(), ce.mean(), brier.mean(), probs

    model.train()
    step, t_start, win = 0, time.perf_counter(), {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0, "rows": 0}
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
                       "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"step {step}/{total} ep {epoch} loss {rec['loss']:.4f} ce {rec['ce']:.4f} brier {rec['brier']:.4f} "
                      f"acc {rec['acc']:.3f} gnorm {rec['grad_norm']:.3f} lr {rec['lr']:.2e} "
                      f"peak {rec['peak_gb']}GB eta {rec['eta_s'] / 60:.0f}min", flush=True)
                win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0, "rows": 0}
    peft_model.save_pretrained(str(out / "adapter"))
    (out / "adapter" / "readout.json").write_text(json.dumps({"attention": "set", "readout": "d1", "head": a.head,
                                                              "revision": D1_REVISION}))
    print(f"TRAIN_D1_OK {step} steps in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
