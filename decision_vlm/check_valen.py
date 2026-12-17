"""CPU pre-launch checks for arm E (Valen-Decision-1.5-9B). No GPU is used (CUDA_VISIBLE_DEVICES="").

1. decks: compile every train / valpub / devselect row with Valen's Compiler (frozen option order, capped
   images): token lengths, rows over max-len, candidate-position sanity (each position is the last token of
   its "<key>: <text>" line, the decision position is the ':' of "Question 1 Decision:"), one rendered
   prompt per dataset. Writes train_cls.valen_lengths.json (the trainer's batching cache).
   The holdout deck is not opened.
2. --model-test: load the model on CPU (bf16, fp32 head) and, for N valpub rows whose capped images are
   saved as lossless PNGs, compare (a) Valen's own model.predict() on those files with (b) this project's
   batched path (PILCompiler + forward_states), single and batched (padding). Also lists the LoRA targets.

  python -m decision_vlm.check_valen --model $VALEN --data $DATA --out $WORKDIR/data/valen_check [--model-test 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from decision_vlm.score_d1 import images_for, load_rows
from decision_vlm.score_valen import VALEN_REVISION, compile_row, make_compiler

_C = None


def _init(model_dir):
    global _C
    import torch
    from transformers import AutoConfig, AutoProcessor

    torch.set_num_threads(1)
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    _C = (make_compiler(model_dir, AutoProcessor.from_pretrained(model_dir, trust_remote_code=True), cfg),)


def _one(row):
    compiler = _C[0]
    st = compile_row(compiler, row, list(row["question"]["criteria"]))
    b = st.questions[0].branches[0]
    ids = st.inputs["input_ids"][0]
    tok = compiler.tokenizer
    bad = []
    for j, (pos, span) in enumerate(zip(b.candidate_positions, b.candidate_spans)):
        if pos != span[1] - 1:
            bad.append(f"cand{j} pos {pos} != span end-1 {span[1] - 1}")
        if tok.decode(ids[pos + 1:pos + 2]) != "\n":
            bad.append(f"cand{j} not followed by newline")
    if not tok.decode(ids[max(0, b.decision_position - 3):b.decision_position + 1]).rstrip().endswith("Decision:"):
        bad.append("decision position not at 'Decision:'")
    grid = st.inputs.get("image_grid_thw")
    return {"id": row["id"], "dataset": row["meta"]["dataset"], "len": st.compute_tokens,
            "k": len(b.candidate_positions), "prefix": b.context_span[1],
            "img_tokens": [int(g.prod()) // 4 for g in grid] if grid is not None else [], "bad": bad}


def deck_pass(model_dir, data, out, workers, max_len):
    report = {}
    for name in ("train", "valpub", "devselect"):
        path = Path(data) / f"{name}_cls.jsonl"
        rows = load_rows(path)
        t0 = time.perf_counter()
        with Pool(workers, initializer=_init, initargs=(model_dir,)) as pool:
            res = pool.map(_one, rows, chunksize=16)
        lens = [r["len"] for r in res]
        bad = [r for r in res if r["bad"]]
        per = defaultdict(list)
        for r in res:
            per[r["dataset"]].append(r["len"])
        report[name] = {"rows": len(rows), "max_len": max(lens), "mean_len": round(sum(lens) / len(lens), 1),
                        "over_max_len": sum(l > max_len for l in lens), "bad_rows": len(bad),
                        "bad_examples": bad[:5], "k_hist": dict(Counter(r["k"] for r in res)),
                        "per_dataset_max_len": {d: max(v) for d, v in per.items()},
                        "max_img_tokens": max((t for r in res for t in r["img_tokens"]), default=0),
                        "seconds": round(time.perf_counter() - t0)}
        print(name, json.dumps(report[name]), flush=True)
        if name == "train":
            key = {"revision": VALEN_REVISION, "rows": len(rows), "ids": [rows[0]["id"], rows[-1]["id"]]}
            path.with_suffix(".valen_lengths.json").write_text(json.dumps({"key": key, "lengths": lens}))
        # one rendered prompt per dataset (images collapsed)
        _init(model_dir)
        import re
        seen = set()
        with open(Path(out) / f"prompts_{name}.txt", "w", encoding="utf-8") as f:
            for r in rows:
                if r["meta"]["dataset"] in seen:
                    continue
                seen.add(r["meta"]["dataset"])
                st = compile_row(_C[0], r, list(r["question"]["criteria"]))
                text = _C[0].tokenizer.decode(st.inputs["input_ids"][0])
                text = re.sub(r"((<[^<>\s]+>))\1{3,}", lambda m: f"{m.group(1)}x{len(m.group(0)) // len(m.group(1))}", text)
                f.write(f"===== {r['meta']['dataset']} {r['id']}\n{text}\n\n")
    return report


def model_test(model_dir, data, n):
    import torch
    from transformers import AutoProcessor

    from decision_vlm.score_valen import LETTERS, forward_states, load_model, runtime
    from decision_vlm.train_valen import lora_targets

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    t0 = time.perf_counter()
    model = load_model(model_dir, "cpu").eval()
    print(f"model loaded on CPU in {time.perf_counter() - t0:.0f}s; head dtype "
          f"{next(model.head.parameters()).dtype}; mask {model.full_attention_mask}", flush=True)
    targets, skipped = lora_targets(model)
    out = {"lora_modules": len(targets), "lora_kinds": sorted({t.split('.')[-1] for t in targets}),
           "linear_without_proj": skipped}
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    compiler = make_compiler(model_dir, processor, model.config)
    _, collate = runtime(model_dir)
    rows = load_rows(Path(data) / "valpub_cls.jsonl")
    # first n rows from distinct datasets, smallest image budget first (CPU time)
    pick, seen = [], set()
    for r in rows:
        if r["meta"]["dataset"] not in seen and len(r["media"]) == 1:
            pick.append(r)
            seen.add(r["meta"]["dataset"])
        if len(pick) == n:
            break
    cmp = []
    with tempfile.TemporaryDirectory(prefix="decision_vlm-valen-") as tmp, torch.inference_mode():
        mine_states, natives = [], []
        for ri, r in enumerate(pick):
            names = list(r["question"]["criteria"])
            ims = images_for(r, False)
            paths = []
            for k, im in enumerate(ims):
                p = Path(tmp) / f"row{ri}_img{k}.png"  # row ids hold paths and question text
                im.save(p)
                paths.append(str(p))
            content = []
            for k, p in enumerate(paths):
                content += [{"type": "input_text", "text": ("\n" if k else "") + f"Image-{k + 1}: "},
                            {"type": "input_image", "image_url": p}]
            t1 = time.perf_counter()
            res = model.predict({"input": [{"role": "user", "content": content}],
                                 "questions": [{"name": "q", "type": "choice", "instructions": r["question"]["instructions"],
                                                "choices": [{"value": LETTERS[j], "description": n_}
                                                            for j, n_ in enumerate(names)]}]})
            native = [c["probability"] for c in res["answers"][0]["probabilities"]]
            st = compile_row(compiler, r, names)
            single = torch.softmax(forward_states(model, collate, [st], "cpu")[0].double(), -1).tolist()
            mine_states.append(st)
            natives.append(native)
            cmp.append({"id": r["id"], "dataset": r["meta"]["dataset"], "k": len(names),
                        "native": [round(x, 4) for x in native], "mine_single": [round(x, 4) for x in single],
                        "max_abs_single": max(abs(x - y) for x, y in zip(native, single)),
                        "native_tokens": res["usage"]["input_tokens"], "mine_tokens": st.compute_tokens,
                        "seconds": round(time.perf_counter() - t1)})
            print(json.dumps(cmp[-1]), flush=True)
        batched = forward_states(model, collate, mine_states, "cpu")
        for c, z, nat in zip(cmp, batched, natives):
            p = torch.softmax(z.double(), -1).tolist()
            c["max_abs_batched"] = max(abs(x - y) for x, y in zip(nat, p))
    out["compare"] = cmp
    out["max_abs_single"] = max(c["max_abs_single"] for c in cmp)
    out["max_abs_batched"] = max(c["max_abs_batched"] for c in cmp)
    out["tokens_match"] = all(c["native_tokens"] == c["mine_tokens"] for c in cmp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--skip-decks", action="store_true")
    ap.add_argument("--model-test", type=int, default=0, help="N valpub rows for the native-vs-ours comparison")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit('run with CUDA_VISIBLE_DEVICES="" (CPU only)')
    Path(a.out).mkdir(parents=True, exist_ok=True)
    report = {"revision": VALEN_REVISION}
    if not a.skip_decks:
        report["decks"] = deck_pass(a.model, a.data, a.out, a.workers, a.max_len)
    if a.model_test:
        report["model_test"] = model_test(a.model, a.data, a.model_test)
    (Path(a.out) / "check_report.json").write_text(json.dumps(report, indent=1))
    print("CHECK_VALEN_OK" if all(v["bad_rows"] == 0 and v["over_max_len"] == 0
                                  for v in report.get("decks", {}).values()) else "CHECK_VALEN_ISSUES", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
