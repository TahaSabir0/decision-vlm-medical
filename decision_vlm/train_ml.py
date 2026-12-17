"""Train multi-label arm C, B4 (plain Qwen3.5-4B, F's control, causal) or F on the packed layout (decision_vlm.packed): one sequence per case, its label questions as
branches. Arm C's recipe otherwise (OneJev train.sft `81ce62f`, as decision_vlm.train_pplx re-implements it):
LoRA r/alpha/dropout on every language-model `*proj` Linear (C: OneJev's linear_projection_modules; F: the same rule
on Perplexity's backbone), adapters fp32 on a bf16 base, no autocast, readout frozen (C: LM head; F: Perplexity's
linear readout), CE + brier_weight * Brier over (yes, no) per label decision, mean over the decisions of a
micro-batch, micro-batches weighted by their share of the step's decisions; AdamW (0.9, 0.95), eps 1e-8, cosine with
warmup_frac warmup, grad clip; gradient checkpointing (non-reentrant).
Unit of batching = a case: length-sorted micro-batches (<= batch_tokens padded packed tokens, <= max_cases cases)
shuffled with seed + epoch, accumulated to >= accum_cases cases per step. Per (seed, epoch, case) the label questions
are shuffled; for C each question's yes/no order is shuffled too (OneJev render_example), F's noul order is fixed.

  python -m decision_vlm.train_ml --arm C --model $ELEPHANT --train $DATA/train_ml.jsonl --out <run> --lr 1e-4 --epochs 1 ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from decision_vlm.packed import bce_brier, group_cases
from decision_vlm.train_d1 import length_bucket_batches, plan_steps


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["C", "B4", "F"], required=True)
    for name, typ in [("--model", str), ("--train", str), ("--out", str), ("--lr", float), ("--epochs", int),
                      ("--warmup-frac", float), ("--weight-decay", float), ("--max-grad-norm", float),
                      ("--lora-r", int), ("--lora-alpha", int), ("--lora-dropout", float),
                      ("--brier-weight", float), ("--max-len", int), ("--batch-tokens", int),
                      ("--max-cases", int), ("--accum-cases", int), ("--seed", int), ("--grad-ckpt", int)]:
        p.add_argument(name, type=typ, required=True)
    p.add_argument("--max-steps", type=int, default=0, help="> 0: smoke run")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def load_backend(arm, model_path, device, train: bool):
    """(backend, model to wrap with LoRA, extra meta). Patches are installed first (768² cap)."""
    import torch

    if arm in ("C", "B4"):
        from decision_vlm import patches

        patches.install(blank_images=False)
        from qev.readout import Readout, ReadoutConfig
        from train import common

        from decision_vlm.packed import B4Backend, CBackend

        attention = "noncausal" if arm == "C" else "causal"
        bundle = common.load_bundle(model_path, device=device, dtype="bfloat16", train=train, multimodal=True)
        bundle.readout = Readout.attach(bundle.model, ReadoutConfig(attention=attention, readout="slot_lm"),
                                        slot_ids=bundle.slot_ids, device=torch.device(device))
        mask = ("elephant block_bidirectional, packed exactly (decision_vlm.packed)" if arm == "C" else
                "Qwen causal, label blocks isolated = separate prompts, packed exactly (decision_vlm.packed)")
        return (CBackend if arm == "C" else B4Backend)(bundle), {"mask": mask, "readout": "slot_lm (LM head, frozen)"}
    from decision_vlm.packed import FBackend
    from decision_vlm.score_pplx import PPLX_REVISION, runtime

    if (Path(model_path) / "REVISION").read_text().strip() != PPLX_REVISION:
        raise SystemExit("snapshot revision mismatch")
    pplx_decider, _ = runtime(model_path)
    decider = pplx_decider.Decider.from_pretrained(model_path, device=device, fast=False, mode="isolated",
                                                   max_length=None, locate=False)
    return FBackend(decider), {"mask": "pplx isolated layout (their training layout)", "revision": PPLX_REVISION,
                               "readout": "pplx linear readout, frozen"}


def lora_targets(backend):
    import torch

    if backend.arm in ("C", "B4"):
        from train import common

        return common.linear_projection_modules(backend.bundle.model), []
    keep, skipped = [], []
    for name, module in backend.decider.backbone.named_modules():
        if type(module) is not torch.nn.Linear or not name.startswith("language_model."):
            continue
        (keep if "proj" in name.rsplit(".", 1)[-1] else skipped).append(name)
    return keep, skipped


def lengths_cached(backend, rows, cases, train_path):
    """Packed length per case; cached next to the deck (key: arm, rows, first/last id)."""
    cache = Path(train_path).with_suffix(f".packed{backend.arm}_lengths.json")
    key = {"arm": backend.arm, "rows": len(rows), "cases": len(cases), "ids": [rows[0]["id"], rows[-1]["id"]]}
    got = json.loads(cache.read_text()) if cache.exists() else {}
    if got.get("key") == key:
        return got["lengths"]
    lengths = [backend.length(rows, c) for c in cases]
    cache.write_text(json.dumps({"key": key, "lengths": lengths}))
    return lengths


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
    backend, bmeta = load_backend(a.arm, a.model, a.device, train=True)
    base = backend.bundle.model if a.arm in ("C", "B4") else backend.decider.backbone

    targets, skipped = lora_targets(backend)
    kinds = sorted({n.split(".")[-1] for n in targets})
    torch.manual_seed(a.seed)
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      target_modules=targets, **({"task_type": "CAUSAL_LM"} if a.arm in ("C", "B4") else {}))
    peft_model = get_peft_model(base, lcfg)
    if a.arm in ("C", "B4"):
        backend.bundle.model = peft_model
    for prm in peft_model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
    params = [p for p in peft_model.parameters() if p.requires_grad]
    if a.arm == "F" and any(p.requires_grad for p in backend.decider.readout.parameters()):
        raise SystemExit("Perplexity's readout must stay frozen")
    n_train = sum(p.numel() for p in params)
    print(f"LoRA: {len(targets)} modules, kinds {kinds}, {n_train:,} trainable params", flush=True)
    if a.grad_ckpt:
        if a.arm in ("C", "B4"):
            peft_model.enable_input_require_grads()
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            peft_model.config.use_cache = False
        else:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    from decision_vlm.score_d1 import load_rows

    rows = load_rows(a.train)
    cases = group_cases(rows)
    t0 = time.perf_counter()
    lengths = lengths_cached(backend, rows, cases, a.train)
    usable = [i for i in range(len(cases)) if lengths[i] <= a.max_len]
    n_dec = sum(len(c) for c in cases)
    print(f"{len(cases)} cases, {n_dec} label decisions; packed length max {max(lengths)}, mean "
          f"{sum(lengths) / len(lengths):.0f}; {len(cases) - len(usable)} over max-len; {time.perf_counter() - t0:.0f}s",
          flush=True)

    def plan(epoch):
        b = length_bucket_batches([lengths[i] for i in usable], a.batch_tokens, a.max_cases, shuffle_seed=a.seed + epoch)
        return plan_steps([[usable[j] for j in bb] for bb in b], a.accum_cases)

    steps0 = plan(0)
    total = len(steps0) * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warmup = max(1, int(round(a.warmup_frac * total)))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95), eps=1e-8)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=max(total, 1))
    meta = {"arm": a.arm, "model": a.model, "args": vars(a), **bmeta, "lora_modules": len(targets), "lora_kinds": kinds,
            "linear_without_proj": skipped, "trainable_params": n_train, "cases": len(cases), "decisions": n_dec,
            "usable_cases": len(usable), "steps_per_epoch": len(steps0), "total_steps": total, "warmup": warmup,
            "torch": torch.__version__, "transformers": transformers.__version__}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(steps0)} steps/epoch, {total} total, {warmup} warmup", flush=True)

    peft_model.train()
    step, t_start = 0, time.perf_counter()
    win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0, "dec": 0}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(a.epochs):
        for mbs in (steps0 if epoch == 0 else plan(epoch)):
            if a.max_steps and step >= a.max_steps:
                break
            n_step = sum(len(cases[c]) for b in mbs for c in b)
            agg = torch.zeros(4, dtype=torch.float64, device=device)
            for b in mbs:
                items = [backend.encode(rows, cases[c], seed=a.seed * 1000003 + epoch * 1000033 + c, augment=True)
                         for c in b]
                yes = torch.tensor([float(next(iter(rows[i]["target"])) == "yes") for it in items for i in it.block_rows],
                                   device=device)
                try:
                    z2 = backend.forward(items, device)
                    loss, ce, brier, probs = bce_brier(z2, yes, a.brier_weight)
                    w = len(yes) / n_step
                    (loss * w).backward()
                finally:
                    backend.clear()
                with torch.no_grad():
                    correct = ((probs[:, 0] >= 0.5).float() == yes).float().sum()
                    agg += torch.stack([loss.detach() * w, ce.detach() * w, brier.detach() * w, correct]).double()
            gnorm = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            ag = agg.tolist()
            for k, v in zip(("loss", "ce", "brier"), ag[:3]):
                win[k] += v
            win["acc"] += ag[3] / n_step
            win["n"] += 1
            win["dec"] += n_step
            if step % a.log_every == 0 or step == total:
                el = time.perf_counter() - t_start
                rec = {"step": step, "epoch": epoch, **{k: win[k] / win["n"] for k in ("loss", "ce", "brier", "acc")},
                       "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0], "decisions_per_step": win["dec"] / win["n"],
                       "elapsed_s": round(el), "eta_s": round(el / step * (total - step)),
                       "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"step {step}/{total} ep {epoch} loss {rec['loss']:.4f} ce {rec['ce']:.4f} brier {rec['brier']:.4f} "
                      f"acc {rec['acc']:.3f} gnorm {rec['grad_norm']:.3f} lr {rec['lr']:.2e} "
                      f"peak {rec['peak_gb']}GB {el / step:.1f}s/step eta {rec['eta_s'] / 60:.0f}min", flush=True)
                win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0, "dec": 0}
    adir = out / "adapter"
    peft_model.save_pretrained(str(adir))
    if a.arm in ("C", "B4"):
        backend.bundle.readout.save(adir)  # readout.json: attention (non)causal, slot_lm (as train.sft)
    (adir / "packed_ml.json").write_text(json.dumps({"arm": a.arm, "layout": bmeta["mask"], "readout": bmeta["readout"],
                                                     **({"revision": bmeta["revision"]} if a.arm == "F" else {})}))
    print(f"TRAIN_ML_OK {step} steps in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
