"""CPU-only pre-launch checks (no model weights loaded, no GPU):
  1. counted prompt lengths (TokenCounter + our 768² cap) == the processor's real lengths, on N real rows
     per dataset and deck, for both base checkpoints;
  2. the slot letters are the same token ids in Qwen3.5-9B and elephant-1;
  3. one rendered prompt per dataset (written to --out for reading), token length stats per deck.

  python -m decision_vlm.check --out $WORKDIR/data/check
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

from decision_vlm import patches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_dataset", type=int, default=8)
    a = ap.parse_args()
    patches.install()
    from train import common, mm

    data = Path(os.environ["DATA"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {"qwen": os.environ["QWEN35"], "elephant": os.environ["ELEPHANT"]}
    slots, report, ok = {}, {}, True
    for mname, mpath in models.items():
        bundle = common.load_bundle(mpath, device="cpu", multimodal=True, load_model=False)
        slots[mname] = bundle.slot_ids
        for deck in ("train", "devselect", "valpub", "holdout"):
            rows = common.load_rows(data / f"{deck}_cls.jsonl")
            by = collections.defaultdict(list)
            for r in rows:
                by[r["meta"]["dataset"]].append(r)
            sample = [r for rs in by.values() for r in rs[: a.per_dataset]]

            def render(row, i):
                return common.render_example(row, bundle.template_for(row), i, seed=None).prompt

            bad = mm.check_lengths(bundle, sample, render, limit=len(sample))
            lens = sorted(bundle.prompt_length(render(r, i), r) for i, r in enumerate(rows))
            report[f"{mname}/{deck}"] = {"checked": len(sample), "mismatch": bad[:5], "n_mismatch": len(bad),
                                         "tokens_p50": lens[len(lens) // 2], "tokens_p99": lens[int(.99 * len(lens))],
                                         "tokens_max": lens[-1], "total_tokens": sum(lens)}
            print(mname, deck, report[f"{mname}/{deck}"], flush=True)
            ok &= not bad
            if deck == "train":
                with open(out / f"prompts_{mname}.txt", "w", encoding="utf-8") as f:
                    for ds, rs in sorted(by.items()):
                        ex = common.render_example(rs[0], bundle.template_for(rs[0]), 0, seed=None)
                        f.write(f"===== {ds}  labels {ex.labels}  target {ex.target}\n{ex.prompt}\n\n")
                        shuffled = common.render_example(rs[0], bundle.template_for(rs[0]), 0, seed=7, augment=True)
                        f.write(f"----- {ds} training rendering (seed 7)  labels {shuffled.labels}  target "
                                f"{shuffled.target}\n{shuffled.prompt[shuffled.suffix_start:]}\n\n")
    same = slots["qwen"] == slots["elephant"]
    report["slot_ids_identical"] = same
    ok &= same
    (out / "check_report.json").write_text(json.dumps(report, indent=1, default=str))
    print("slot ids identical:", same)
    print("CHECK_OK" if ok else "CHECK_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
