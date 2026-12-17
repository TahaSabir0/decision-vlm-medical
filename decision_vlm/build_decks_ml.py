"""Build this project's multi-label decks (train.sft yes/no rows, decision_vlm.multilabel) from the frozen source decks.

Reads only (never writes) the source decks. Writes to --out:
  train_ml.jsonl      source train_ml.jsonl                     (arm A's multi-label training rows)
  devselect_ml.jsonl  source devselect_ml.jsonl                 (inside A's training pool: zero-shot probe only)
  holdout_ml.jsonl    source holdout.jsonl, multi-label slice    (reporting surface; 703 cases expected)
  valpub_ml.jsonl     validation-public-clean, multi-label slice   (selection surface; chestdr only)
  priors_ml.json      training prevalence per (dataset, label)
  build_report_ml.json counts (cases and yes/no rows), labels per dataset, failures

One input case -> one row per label. Every case must round-trip: the gold label set rebuilt from the yes/no targets,
joined with the deck's separator, scores as the deck's own answer string (exact match after the scorer's split +
lowercase), and every image must exist. Any failure aborts.

  python -m decision_vlm.build_decks_ml --out $WORKDIR/data
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

from decision_vlm.build_decks import EXCLUDED_DATASETS, SOURCE, VALPUB, media_for, read_jsonl
from decision_vlm.multilabel import YES, answer_string, to_binary_rows
from decision_vlm.options import state_text

TASK = "multi-label classification"


def scorer_set(s):
    """The label set as evaluation.calculate_multilabel_metrics sees it."""
    return {x.strip().lower() for x in re.split(r"[;,]", s) if x.strip()}


def valpub_records():
    recs = []
    for r in read_jsonl(VALPUB):
        if r.get("task") != TASK or r["dataset"] in EXCLUDED_DATASETS:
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
            media = media_for(rec["images"])
            brows = to_binary_rows(rec, media, split, state_text(len(media)))
            m = brows[0]["meta"]
            gold = [r["meta"]["label_index"] for r in brows if next(iter(r["target"])) == YES]
            if scorer_set(answer_string(m["labels"], gold, m["sep"])) != scorer_set(rec["answer"]):
                raise ValueError("round-trip mismatch")
            rows.extend(brows)
        except Exception as e:  # noqa: BLE001
            fails.append({"id": rec["id"], "dataset": rec["dataset"], "error": f"{type(e).__name__}: {e}"[:300]})
    return rows, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sources = {
        "train": read_jsonl(f"{SOURCE}/train_ml.jsonl"),
        "devselect": read_jsonl(f"{SOURCE}/devselect_ml.jsonl"),
        "holdout": [r for r in read_jsonl(f"{SOURCE}/holdout.jsonl") if r["task"] == TASK],
        "valpub": valpub_records(),
    }
    report, all_fails = {}, {}
    for split, recs in sources.items():
        if any(r.get("task", TASK) != TASK for r in recs):
            raise SystemExit(f"{split}: non-multi-label rows in the source deck")
        rows, fails = convert(recs, split)
        all_fails[split] = fails
        cases = collections.Counter(r["meta"]["dataset"] for r in rows if r["meta"]["label_index"] == 0)
        nlab = collections.defaultdict(collections.Counter)
        npos = collections.defaultdict(collections.Counter)
        for r in rows:
            if r["meta"]["label_index"] == 0:
                nlab[r["meta"]["dataset"]][r["meta"]["n_labels"]] += 1
            if next(iter(r["target"])) == YES:
                npos[r["meta"]["dataset"]][r["meta"]["case_id"]] += 1
        report[split] = {"cases_in": len(recs), "cases_out": sum(cases.values()), "rows_out": len(rows),
                         "n_fail": len(fails), "cases_by_dataset": dict(cases),
                         "n_labels": {d: dict(c) for d, c in nlab.items()},
                         "mean_gold_labels": {d: round(sum(c.values()) / max(len(c), 1), 3) for d, c in npos.items()}}
        with open(f"{a.out}/{split}_ml.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(recs)} cases in, {sum(cases.values())} out ({len(rows)} yes/no rows), "
              f"{len(fails)} failed; {dict(cases)}", flush=True)
        if split == "train":
            prev = collections.defaultdict(lambda: [0, 0])
            for r in rows:
                k = r["meta"]["dataset"] + "|" + r["meta"]["label"]
                prev[k][0] += next(iter(r["target"])) == YES
                prev[k][1] += 1
            json.dump({k: {"pos": p, "n": n, "rate": round(p / n, 4)} for k, (p, n) in sorted(prev.items())},
                      open(f"{a.out}/priors_ml.json", "w"), indent=1)
    report["failures"] = all_fails
    json.dump(report, open(f"{a.out}/build_report_ml.json", "w"), indent=1)
    n_fail = sum(len(v) for v in all_fails.values())
    if n_fail:
        print(f"FAILED: {n_fail} cases did not convert; see build_report_ml.json", flush=True)
        for split, fails in all_fails.items():
            for f_ in fails[:5]:
                print("  ", split, f_, flush=True)
        sys.exit(1)
    print("BUILD_ML_OK", flush=True)


if __name__ == "__main__":
    main()
