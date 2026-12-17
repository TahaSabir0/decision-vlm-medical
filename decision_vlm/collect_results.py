"""Collect the compact results this repository ships (results/summary.json). CPU only, no model calls.

  python -m decision_vlm.collect_results --root <dir with run folders> --out results/summary.json

<root> is the same folder decision_vlm.paper_stats reads: one sub-folder per run (metrics_final.json / metrics_ml_final.json /
metrics_valpub.json, holdout predictions under final/ or preds/) plus the zero-shot probe folders. Everything written
here is derived from those files: per-seed, per-dataset scores; calibration; macro risk-coverage curves; reliability
bins; zero-shot probes; and the valpub recipe sweep. decision_vlm.make_figures draws every figure from this file and
results/paper_stats.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from decision_vlm.paper_stats import CLS_ARMS, ML_ARMS, load_cls, softmax

ARM_INFO = {
    "A'": {"model": "Qwen3.5-9B", "size": "9B", "format": "generative (read as option probabilities)",
           "start": "Qwen/Qwen3.5-9B", "label": "Qwen3.5-9B · generative"},
    "A": {"model": "Qwen3.5-9B", "size": "9B", "format": "generative", "start": "Qwen/Qwen3.5-9B",
          "label": "Qwen3.5-9B · generative"},
    "B": {"model": "Qwen3.5-9B", "size": "9B", "format": "decision", "start": "Qwen/Qwen3.5-9B",
          "label": "Qwen3.5-9B · decision"},
    "C": {"model": "elephant-1", "size": "9B", "format": "decision", "start": "baselabs/elephant-1",
          "label": "elephant-1 9B · decision"},
    "E": {"model": "Valen-Decision-1.5", "size": "9B", "format": "decision",
          "start": "Valen-Team/Valen-Decision-1.5-9B", "label": "Valen-Decision 9B · decision"},
    "B4": {"model": "Qwen3.5-4B", "size": "4B", "format": "decision", "start": "Qwen/Qwen3.5-4B",
           "label": "Qwen3.5-4B · decision"},
    "F": {"model": "pplx-decider-flash-v1.3", "size": "4B", "format": "decision",
          "start": "perplexity-ai/pplx-decider-flash-v1.3", "label": "pplx-decider-flash 4B · decision"},
    "D": {"model": "d1-2B", "size": "2B", "format": "decision", "start": "LiquidAI/d1-2B",
          "label": "d1-2B · decision"},
}
ARM_INFO["C-ML"] = dict(ARM_INFO["C"])
ARM_INFO["B4-ML"] = dict(ARM_INFO["B4"])
ARM_INFO["F-ML"] = dict(ARM_INFO["F"])

ZERO_SHOT = {  # model -> (image run, blank-image run), devselect surface
    "Qwen3.5-9B": ("dvlm_probe_zs/qwen_causal", "dvlm_probe_zs/qwen_causal_blank"),
    "elephant-1 9B": ("dvlm_probe_zs/elephant_noncausal", "dvlm_probe_zs/elephant_noncausal_blank"),
    "Valen-Decision 9B": ("dvlm_E_valenzs/valen", "dvlm_E_valenzs/valen_blank"),
    "pplx-decider-flash 4B": ("dvlm_pplxflash_zs/pplx", "dvlm_pplxflash_zs/pplx_blank"),
    "d1-2B": ("dvlm_D_d1zs/d1", "dvlm_D_d1zs/d1_blank"),
}
ZS_TO_ARM = {"Qwen3.5-9B": "B", "elephant-1 9B": "C", "Valen-Decision 9B": "E", "pplx-decider-flash 4B": "F",
             "d1-2B": "D"}

SWEEP = {  # valpub-only recipe sweep on arm C (elephant-1 9B), seed 1337
    "1 epoch, lr 2e-5": "dvlm_C_lr2e-5_s1337",
    "1 epoch, lr 1e-4": "dvlm_C_lr1e-4_s1337",
    "3 epochs, lr 2e-5": "dvlm_C_lr2e-5_s1337_ep3",
    "3 epochs, lr 1e-4 (selected)": "dvlm_C_lr1e-4_s1337_ep3",
    "30% data, 3 ep, lr 1e-4, r32": "dvlm_C_lr1e-4_s1337_ep3_sub30",
    "30% data, 3 ep, lr 1e-4, r64": "dvlm_C_lr1e-4_s1337_ep3_sub30_r64",
    "30% data, 3 ep, lr 2e-4, r32": "dvlm_C_lr2e-4_s1337_ep3_sub30",
}

GRID = np.linspace(0.05, 1.0, 96)


def r4(x):
    return None if x is None else round(float(x), 4)


def cls_arm(root, runs):
    seeds = []
    for run in runs:
        m = json.load(open(root / run / "metrics_final.json"))
        h = m["decks"]["holdout"]
        v = json.load(open(root / run / "metrics_valpub.json"))["decks"]["valpub"] \
            if (root / run / "metrics_valpub.json").exists() else m["decks"].get("valpub")
        seeds.append({
            "run": run, "seed": int(run.split("_s")[-1].split("_")[0]), "T": r4(m["selection"]["T"]),
            "holdout_ba": h["ba_tau0"]["macro"], "holdout_ba_by_dataset": h["ba_tau0"]["by_dataset"],
            "valpub_ba": v["ba_tau0"]["macro"] if v else None,
            "ece_raw": h["calib_raw"]["macro"]["ece"], "ece_T": h["calib_T"]["macro"]["ece"],
            "brier_T": h["calib_T"]["macro"]["brier"], "nll_T": h["calib_T"]["macro"]["nll"],
            "n": h["n"]})
    return seeds


def ml_arm(root, runs):
    seeds = []
    for run in runs:
        seed = int(run.split("_s")[-1].split("_")[0])
        if run.startswith("gen_"):
            from decision_vlm.paper_stats import load_ml, ml_counts
            d = load_ml(root, run)
            by = {}
            for ds in sorted({v["dataset"] for v in d.values()}):
                tp = fp = fn = 0
                for v in d.values():
                    if v["dataset"] == ds:
                        a, b, c = ml_counts(v["pred"], v["gold"])
                        tp, fp, fn = tp + a, fp + b, fn + c
                p = tp / (tp + fp) if tp + fp else 0.0
                r = tp / (tp + fn) if tp + fn else 0.0
                by[ds] = round(2 * p * r / (p + r) if p + r else 0.0, 4)
            seeds.append({"run": run, "seed": seed, "holdout_f1": round(float(np.mean(list(by.values()))), 4),
                          "holdout_f1_by_dataset": by})
            continue
        m = json.load(open(root / run / "metrics_ml_final.json"))
        h = m["decks"]["holdout"]
        seeds.append({"run": run, "seed": seed, "T": r4(m["selection"]["T"]),
                      "holdout_f1": h["f1_tau05"]["macro"], "holdout_f1_by_dataset": h["f1_tau05"]["by_dataset"],
                      "ece_raw": h["calib_raw"].get("macro", {}).get("ece"),
                      "ece_T": h["calib_T"].get("macro", {}).get("ece")})
    return seeds


def curves_and_bins(root, runs):
    """Macro (over datasets) accuracy among the most confident questions vs coverage, mean over seeds; and pooled
    10-bin reliability (top-label confidence vs accuracy), raw and at the valpub T, pooled over seeds."""
    acc_curves, bins = [], {"raw": np.zeros((10, 3)), "T": np.zeros((10, 3))}
    for run in runs:
        d, t = load_cls(root, run)
        rows = [json.loads(l) for l in open(_pred(root, run), encoding="utf-8") if l.strip()]
        dss = sorted({v["dataset"] for v in d.values()})
        per_ds = []
        for ds in dss:
            ids = [i for i, v in d.items() if v["dataset"] == ds]
            conf = np.array([d[i]["conf"] for i in ids])
            corr = np.array([float(d[i]["pred"] == d[i]["gold"]) for i in ids])
            o = np.argsort(-conf, kind="stable")
            cum = np.cumsum(corr[o]) / np.arange(1, len(o) + 1)
            per_ds.append([cum[max(1, int(round(c * len(o)))) - 1] for c in GRID])
        acc_curves.append(np.mean(per_ds, axis=0))
        for r in rows:
            k = int(np.argmax(r["logits"]))
            ok = float(k == r["gold"])
            for key, temp in (("raw", 1.0), ("T", t)):
                c = float(softmax(r["logits"], temp).max())
                b = min(int(c * 10), 9)
                bins[key][b] += (1, c, ok)
    rel = {}
    for key, a in bins.items():
        rel[key] = [{"bin": i, "n": int(a[i, 0]), "conf": r4(a[i, 1] / a[i, 0]) if a[i, 0] else None,
                     "acc": r4(a[i, 2] / a[i, 0]) if a[i, 0] else None} for i in range(10)]
    return {"coverage": [r4(c) for c in GRID], "accuracy": [r4(x) for x in np.mean(acc_curves, axis=0)]}, rel


def _pred(root, run):
    for sub in ("final", "preds"):
        p = root / run / sub / "holdout.preds.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError(run)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    root = a.root
    out = {"arms": ARM_INFO, "classification": {}, "multilabel": {}, "selective_curves": {}, "reliability": {},
           "zero_shot": {}, "recipe_sweep_valpub": {}}
    for arm, runs in CLS_ARMS.items():
        out["classification"][arm] = cls_arm(root, runs)
        out["selective_curves"][arm], out["reliability"][arm] = curves_and_bins(root, runs)
    for arm, runs in ML_ARMS.items():
        out["multilabel"][arm] = ml_arm(root, runs)
    for name, (img, blank) in ZERO_SHOT.items():
        mi = json.load(open(root / img / "metrics.json"))["decks"]["devselect"]
        mb = json.load(open(root / blank / "metrics.json"))["decks"]["devselect"]
        out["zero_shot"][name] = {"arm": ZS_TO_ARM[name], "devselect_ba": mi["ba_tau0"]["macro"],
                                  "devselect_ba_blank": mb["ba_tau0"]["macro"],
                                  "ece_raw": mi["calib_raw"]["macro"]["ece"],
                                  "by_dataset": mi["ba_tau0"]["by_dataset"]}
    for name, run in SWEEP.items():
        m = json.load(open(root / run / "metrics_valpub.json"))["decks"]["valpub"]
        out["recipe_sweep_valpub"][name] = {"ba": m["ba_tau0"]["macro"], "ece_raw": m["calib_raw"]["macro"]["ece"],
                                            "ece_T": m["calib_T"]["macro"]["ece"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("COLLECT_OK", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
