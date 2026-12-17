"""Build this project's cls decks (train.sft row format) from the frozen source decks.

Reads only (never writes) the source decks. Writes to --out:
  train_cls.jsonl     source train_cls.jsonl            (A's exact training rows, 15,218)
  devselect_cls.jsonl source devselect_cls.jsonl        (inside A's training pool: zero-shot probe only)
  holdout_cls.jsonl   source holdout.jsonl, cls slice   (reporting surface, 1,689)
  valpub_cls.jsonl    validation-public-clean, cls slice  (selection surface: LR, temperature, prior correction)
  priors.json         training gold frequencies per (dataset, option set)
  build_report.json   counts, option-count histograms, failures

Every row must round-trip: the gold option's answer string equals the deck's answer (case-insensitive,
as the scorer compares), and every image must exist. Any failure aborts.

  python -m decision_vlm.build_decks --out $WORKDIR/data
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

from decision_vlm.options import parse, to_sft_row

# Frozen source decks exported from the FLARE internal splits (internal_splits_v2, seed 1337; see README).
SOURCE = os.environ.get("SOURCE_DECKS", "source_decks")
VALPUB = os.environ.get("VALPUB", "internal_splits_v2/validation-public-clean.jsonl")
MAX_IMAGES = 4                       # baseline export: MAX_IMAGES: first 4 images kept
EXCLUDED_DATASETS = {"endo"}         # baseline export: EXCLUDED_DATASETS


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def media_for(paths):
    from PIL import Image

    out = []
    for p in paths[:MAX_IMAGES]:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        with Image.open(p) as im:
            w, h = im.size
        out.append({"type": "image", "path": p, "h": h, "w": w})
    return out


def valpub_records():
    """validation-public-clean cls rows mapped to source deck keys, with the source decks' row filter."""
    recs = []
    for r in read_jsonl(VALPUB):
        if r.get("task") != "classification" or r["dataset"] in EXCLUDED_DATASETS:
            continue
        if r.get("flagged_bug") or r.get("leaked"):
            continue
        recs.append({"id": r["sample_key"], "question": r["question"], "answer": str(r["answer"]),
                     "dataset": r["dataset"], "images": list(r["image"]),
                     "image_group": "|".join(sorted(p.split("FLARE-MLLM-2D/", 1)[-1] for p in r["image"]))})
    return recs


def convert(recs, split):
    rows, fails = [], []
    for rec in recs:
        try:
            row = to_sft_row(rec, media_for(rec["images"]), split)
            gold_name = next(iter(row["target"]))
            # exact match (not just the scorer's case-insensitive one): A' scores these exact strings
            if row["meta"]["answers"][gold_name] != str(rec["answer"]).strip():
                raise ValueError("round-trip mismatch")
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            fails.append({"id": rec["id"], "dataset": rec["dataset"], "error": f"{type(e).__name__}: {e}"[:300]})
    return rows, fails


def option_set_key(row):
    return row["meta"]["dataset"] + "|" + "|".join(sorted(n.lower() for n in row["question"]["criteria"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sources = {
        "train": [r for r in read_jsonl(f"{SOURCE}/train_cls.jsonl")],
        "devselect": [r for r in read_jsonl(f"{SOURCE}/devselect_cls.jsonl")],
        "holdout": [r for r in read_jsonl(f"{SOURCE}/holdout.jsonl") if r["task"] == "classification"],
        "valpub": valpub_records(),
    }
    report, all_fails = {}, {}
    for split, recs in sources.items():
        rows, fails = convert(recs, split)
        all_fails[split] = fails
        by_ds = collections.Counter(r["meta"]["dataset"] for r in rows)
        k_hist = collections.defaultdict(collections.Counter)
        n_img = collections.defaultdict(collections.Counter)
        for r in rows:
            k_hist[r["meta"]["dataset"]][len(r["question"]["criteria"])] += 1
            n_img[r["meta"]["dataset"]][len(r["media"])] += 1
        report[split] = {"n_in": len(recs), "n_out": len(rows), "n_fail": len(fails), "by_dataset": dict(by_ds),
                         "n_options": {d: dict(c) for d, c in k_hist.items()},
                         "n_images": {d: dict(c) for d, c in n_img.items()}}
        with open(f"{a.out}/{split}_cls.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(recs)} in, {len(rows)} out, {len(fails)} failed; {dict(by_ds)}", flush=True)
        if split == "train":
            priors = collections.defaultdict(collections.Counter)
            for r in rows:
                priors[option_set_key(r)][next(iter(r["target"])).lower()] += 1
            json.dump({k: dict(v) for k, v in priors.items()}, open(f"{a.out}/priors.json", "w"), indent=1)

    report["failures"] = all_fails
    json.dump(report, open(f"{a.out}/build_report.json", "w"), indent=1)
    n_fail = sum(len(v) for v in all_fails.values())
    if n_fail:
        print(f"FAILED: {n_fail} rows did not convert; see build_report.json", flush=True)
        for split, fails in all_fails.items():
            for f_ in fails[:5]:
                print("  ", split, f_, flush=True)
        sys.exit(1)
    print("BUILD_OK", flush=True)


if __name__ == "__main__":
    main()
