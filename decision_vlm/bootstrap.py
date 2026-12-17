"""Paired bootstrap of the holdout cls macro BA difference between two runs' saved predictions. CPU only.

Prediction = plain argmax of the saved logits (the headline BA; temperature never changes the argmax).
BA = the FLARE classification metric (flare_eval/evaluation.py, sklearn balanced accuracy on
strip().lower() answer strings), per dataset, then the unweighted macro over datasets, as score_single.py.

Resampling is paired and stratified by dataset: in each replicate, every dataset's questions are drawn with
replacement (same size as the dataset), and the SAME draw is used for both runs. This captures the
uncertainty from which test questions we happened to have; it does not capture seed-to-seed training noise.

  python -m decision_vlm.bootstrap --a <run_a>/final/holdout.preds.jsonl --b <run_b>/final/holdout.preds.jsonl \
      [--n 5000] [--seed 0] [--out file.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flare_eval"))
import evaluation as E  # noqa: E402  (FLARE scorer, unchanged)


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    for r in rows:
        k = max(range(len(r["logits"])), key=r["logits"].__getitem__)
        r["pred_answer"] = r["answers"][k]
    return rows


def ba(gt, pred):
    return E.calculate_classification_metrics(pred, gt)["balanced_accuracy"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    x = ap.parse_args()

    ra, rb = load(x.a), load(x.b)
    assert [r["id"] for r in ra] == [r["id"] for r in rb], "runs are not on the same rows in the same order"
    assert all(p["gold_answer"] == q["gold_answer"] for p, q in zip(ra, rb))
    by_ds = collections.defaultdict(list)
    for i, r in enumerate(ra):
        by_ds[r["dataset"]].append(i)
    dss = sorted(by_ds)

    def macro(idx_by_ds, rows):
        return sum(ba([rows[i]["gold_answer"] for i in idx_by_ds[d]], [rows[i]["pred_answer"] for i in idx_by_ds[d]])
                   for d in dss) / len(dss)

    full_a, full_b = macro(by_ds, ra), macro(by_ds, rb)
    per_ds = {d: {"n": len(by_ds[d]),
                  "a": round(ba([ra[i]["gold_answer"] for i in by_ds[d]], [ra[i]["pred_answer"] for i in by_ds[d]]), 4),
                  "b": round(ba([rb[i]["gold_answer"] for i in by_ds[d]], [rb[i]["pred_answer"] for i in by_ds[d]]), 4)}
              for d in dss}

    rng = random.Random(x.seed)
    diffs = []
    for _ in range(x.n):
        draw = {d: rng.choices(by_ds[d], k=len(by_ds[d])) for d in dss}
        diffs.append(macro(draw, ra) - macro(draw, rb))
    diffs.sort()
    q = lambda p: diffs[min(len(diffs) - 1, int(p * len(diffs)))]  # noqa: E731
    res = {"a": x.a, "b": x.b, "n_rows": len(ra), "n_datasets": len(dss), "replicates": x.n, "seed": x.seed,
           "macro_a": round(full_a, 4), "macro_b": round(full_b, 4), "diff_a_minus_b": round(full_a - full_b, 4),
           "ci95": [round(q(0.025), 4), round(q(0.975), 4)],
           "p_a_gt_b": round(sum(d > 0 for d in diffs) / len(diffs), 4),
           "p_two_sided": round(min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / len(diffs)), 4),
           "per_dataset": per_ds}
    print(json.dumps(res, indent=1))
    if x.out:
        Path(x.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
