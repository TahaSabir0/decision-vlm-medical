"""Fixed stratified subset of a train deck for cheap recipe sweeps.

Stratified by (dataset, gold option name) so every dataset and class keeps its share; at least one row per
stratum; original row order kept. Same seed + fraction -> same rows, so every sweep run sees the same subset.
  python -m decision_vlm.subset --deck data/train_cls.jsonl --frac 0.3 --seed 1337 --out data/train_cls_sub30.jsonl
"""
import argparse
import collections
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.deck, encoding="utf-8")]
    strata = collections.defaultdict(list)
    for i, r in enumerate(rows):
        strata[(r["meta"]["dataset"], next(iter(r["target"])))].append(i)
    rng = random.Random(a.seed)
    keep = set()
    for key in sorted(strata):
        idx = strata[key]
        keep.update(rng.sample(idx, max(1, round(a.frac * len(idx)))))
    with open(a.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if i in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    full = collections.Counter(r["meta"]["dataset"] for r in rows)
    sub = collections.Counter(rows[i]["meta"]["dataset"] for i in keep)
    for ds in sorted(full):
        print(f"{ds:14s} {sub[ds]:5d} / {full[ds]:5d}  ({sub[ds] / full[ds]:.3f})")
    print(f"SUBSET_OK {len(keep)} / {len(rows)} rows, {len(strata)} strata, frac {a.frac}, seed {a.seed} -> {a.out}")


if __name__ == "__main__":
    main()
