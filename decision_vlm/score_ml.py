"""Score multi-label decks with arm C or F on the packed layout (decision_vlm.packed), zero-shot or + adapter from decision_vlm.train_ml.
One pred row per case: labels, (yes, no) logits per label, z = yes - no, gold label indices, gold answer string.
Frozen order (labels in question order; C's frozen yes/no rendering). Metrics later on CPU (decision_vlm.metrics_ml).

--check N: for the first N cases also run each label question on its own (C: OneJev's per-row batch_scores, the path
every cls arm used; F: Perplexity's `separate` mode) and report max |delta z| packed vs per-question.
For C the two are the same computation (exact up to bf16 kernel noise); for F they differ by design (context sees
the questions in `isolated`).

  python -m decision_vlm.score_ml --arm C --model $ELEPHANT --deck valpub=$DATA/valpub_ml.jsonl --out_dir <run>/preds \
      [--adapter <run>/adapter] [--limit-cases N] [--check N] [--blank]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from decision_vlm.packed import case_meta, group_cases
from decision_vlm.train_d1 import length_bucket_batches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C", "B4", "F"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--deck", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit-cases", type=int, default=0)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--blank", action="store_true", help="arm F only: gray images (C: not wired)")
    ap.add_argument("--batch-tokens", type=int, default=32768)
    ap.add_argument("--max-cases", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers

    from decision_vlm.score_d1 import load_rows
    from decision_vlm.train_ml import load_backend

    torch.manual_seed(1337)
    backend, bmeta = load_backend(a.arm, a.model, a.device, train=False)
    if a.blank:
        if a.arm != "F":
            raise SystemExit("--blank is wired for arm F only")
        backend.blank = True
    if a.adapter:
        saved = json.loads((Path(a.adapter) / "packed_ml.json").read_text())
        if saved["arm"] != a.arm:
            raise SystemExit(f"adapter is arm {saved['arm']}")
        from peft import PeftModel

        if a.arm in ("C", "B4"):
            backend.bundle.model = PeftModel.from_pretrained(backend.bundle.model, a.adapter, is_trainable=False)
            backend.bundle.model.eval()
        else:
            PeftModel.from_pretrained(backend.decider.backbone, a.adapter, is_trainable=False)  # in place
            backend.decider.backbone.eval()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"arm": a.arm, "model": a.model, "adapter": a.adapter, **bmeta, "blank": a.blank,
            "torch": torch.__version__, "transformers": transformers.__version__}
    dev = torch.device(a.device)
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = load_rows(path)
        cases = group_cases(rows)
        if a.limit_cases:
            cases = cases[:a.limit_cases]
        t0 = time.perf_counter()
        items = [backend.encode(rows, c, seed=None, augment=False) for c in cases]
        t_enc = time.perf_counter() - t0
        res = {}
        with torch.inference_mode():
            for b in length_bucket_batches([it.length for it in items], a.batch_tokens, a.max_cases, None):
                try:
                    z2 = backend.forward([items[i] for i in b], dev).float().cpu()
                finally:
                    backend.clear()
                cur = 0
                for i in b:
                    k = len(items[i].block_rows)
                    res[i] = z2[cur:cur + k].tolist()
                    cur += k
            check = []
            for i in range(min(a.check, len(cases))):
                ref = backend.reference(rows, cases[i], dev).float().cpu()
                pk = torch.tensor(res[i])
                check.append(float(((pk[:, 0] - pk[:, 1]) - (ref[:, 0] - ref[:, 1])).abs().max()))
        with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            for i, c in enumerate(cases):
                yn = res[i]
                if not all(torch.isfinite(torch.tensor(yn)).view(-1)):
                    raise SystemExit(f"case {i}: non-finite logits")
                f.write(json.dumps({**case_meta(rows, c), "logits_yes_no": [[round(y, 4), round(n, 4)] for y, n in yn],
                                    "z": [round(y - n, 4) for y, n in yn]}, ensure_ascii=False) + "\n")
        dt = time.perf_counter() - t0
        n_dec = sum(len(c) for c in cases)
        meta[f"{name}_cases"] = len(cases)
        meta[f"{name}_decisions"] = n_dec
        meta[f"{name}_seconds"] = round(dt, 1)
        meta[f"{name}_encode_seconds"] = round(t_enc, 1)
        meta[f"{name}_packed_tokens"] = sum(it.length for it in items)
        if check:
            meta[f"{name}_check_max_abs_dz"] = check
        print(f"{name}: {len(cases)} cases / {n_dec} decisions in {dt:.0f}s (encode {t_enc:.0f}s; "
              f"{len(cases) / max(dt, 1e-9):.2f} cases/s); packed tokens {meta[f'{name}_packed_tokens']}"
              + (f"; check max|dz| per case {[round(x, 4) for x in check]}" if check else ""), flush=True)
    meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    (out_dir / "score_meta.json").write_text(json.dumps(meta, indent=1))
    print("SCORE_ML_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
