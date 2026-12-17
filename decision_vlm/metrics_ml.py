"""Multi-label metrics for one run's per-case predictions (decision_vlm.score_ml output). CPU only.

Per case: P(yes) = sigmoid(z / T) per label -> label set (decision_vlm.multilabel.decide) -> answer string -> the FLARE scorer
(micro-F1 per dataset, then the unweighted macro over datasets; never pooled).
  * Headline: tau = 0.5 on the raw P(yes) (fixed rule, nothing selected). A global temperature does not move a
    binary decision at 0.5, so the headline is T-invariant.
  * Secondary: tau chosen on validation-public (grid 0.05..0.95, max micro-F1). Valpub has chestdr only, so the
    tuned tau is chestdr's and is applied unchanged to periapical (labelled as such).
  * Calibration of P(yes) per label decision, per dataset and macro: ECE (10 equal-width bins on P(yes)), Brier,
    NLL; raw and at the valpub T (one global scalar, min NLL on valpub).
  * Diagnostics: label precision / recall, mean predicted vs gold labels per case, fallback rate (no label passed
    tau, the argmax label was emitted).

  python -m decision_vlm.metrics_ml --preds_dir <run>/preds --out <run>/metrics_ml.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from decision_vlm.metrics import SCORER, T_GRID, load
from decision_vlm.multilabel import answer_string, decide

TASK = "multi-label classification"
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def decisions(cases, t=1.0):
    for c in cases:
        g = set(c["gold"])
        for j, z in enumerate(c["z"]):
            yield c["dataset"], sigmoid(z / t), int(j in g)


def nll(cases, t):
    xs = [(p, y) for _, p, y in decisions(cases, t)]
    return sum(-math.log(max(p if y else 1 - p, 1e-12)) for p, y in xs) / max(len(xs), 1)


def fit_t(cases):
    return min(T_GRID, key=lambda t: nll(cases, t)) if cases else 1.0


def flare_f1(cases, tau):
    preds, diag = [], collections.defaultdict(collections.Counter)
    for c in cases:
        py = [sigmoid(z) for z in c["z"]]
        chosen = decide(py, tau)
        preds.append({"TaskType": TASK, "dataset": c["dataset"], "gt_answer": c["gold_answer"],
                      "Answer": answer_string(c["labels"], chosen, c["sep"])})
        d = diag[c["dataset"]]
        d["cases"] += 1
        d["pred"] += len(chosen)
        d["gold"] += len(c["gold"])
        d["fallback"] += int(all(p < tau for p in py))
        d["tp"] += len(set(chosen) & set(c["gold"]))
    with tempfile.TemporaryDirectory() as td:
        pf, mf = os.path.join(td, "p.json"), os.path.join(td, "m.json")
        json.dump(preds, open(pf, "w"))
        subprocess.run([sys.executable, str(SCORER), "--pred_file", pf, "--out_file", mf], check=True,
                       stdout=subprocess.DEVNULL)
        m = json.load(open(mf))
    per = {k.split("/", 1)[1]: round(v["f1_score"], 4) for k, v in m["by_task_dataset"].items()}
    dg = {ds: {"cases": d["cases"], "mean_pred_labels": round(d["pred"] / d["cases"], 3),
               "mean_gold_labels": round(d["gold"] / d["cases"], 3),
               "label_precision": round(d["tp"] / max(d["pred"], 1), 4),
               "label_recall": round(d["tp"] / max(d["gold"], 1), 4),
               "fallback_rate": round(d["fallback"] / d["cases"], 4)} for ds, d in sorted(diag.items())}
    return {"macro": m["task_macro"].get(TASK), "by_dataset": per, "malformed": m["malformed_counts"].get(TASK, 0),
            "diagnostics": dg}


def calib(cases, t):
    by = collections.defaultdict(list)
    for ds, p, y in decisions(cases, t):
        by[ds].append((p, y))
    out = {}
    for ds, xs in sorted(by.items()):
        bins = [[] for _ in range(10)]
        for p, y in xs:
            bins[min(9, int(p * 10))].append((p, y))
        n = len(xs)
        ece = sum(len(b) / n * abs(sum(p for p, _ in b) / len(b) - sum(y for _, y in b) / len(b)) for b in bins if b)
        out[ds] = {"n_decisions": n, "positive_rate": round(sum(y for _, y in xs) / n, 4), "ece": round(ece, 4),
                   "brier": round(sum((p - y) ** 2 for p, y in xs) / n, 4),
                   "nll": round(sum(-math.log(max(p if y else 1 - p, 1e-12)) for p, y in xs) / n, 4)}
    macro = {k: round(sum(v[k] for v in out.values()) / len(out), 4) for k in ("ece", "brier", "nll")} if out else {}
    return {"by_dataset": out, "macro": macro}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", default="valpub")
    a = ap.parse_args()
    decks = {p.name.split(".preds")[0]: load(p) for p in sorted(Path(a.preds_dir).glob("*.preds.jsonl"))}
    res = {"preds_dir": a.preds_dir, "headline": "tau=0.5 on raw P(yes), at least one label", "decks": {}}
    if a.select in decks:
        sel = decks[a.select]
        t_sel = fit_t(sel)
        f1s = {tau: flare_f1(sel, tau)["macro"] for tau in TAU_GRID}
        tau_sel = max(TAU_GRID, key=lambda x: (f1s[x], -abs(x - 0.5)))
        res["selection"] = {"deck": a.select, "T": t_sel, "tau_tuned": tau_sel, "f1_by_tau": f1s,
                            "datasets": sorted({c["dataset"] for c in sel})}
    else:
        t_sel, tau_sel = 1.0, None
        res["selection"] = {"deck": None, "T": 1.0, "tau_tuned": None, "note": f"no {a.select} deck"}
    for name, cases in decks.items():
        d = {"cases": len(cases), "decisions": sum(len(c["z"]) for c in cases), "f1_tau05": flare_f1(cases, 0.5),
             "calib_raw": calib(cases, 1.0), "calib_T": calib(cases, t_sel)}
        if tau_sel is not None:
            d["f1_tau_tuned"] = flare_f1(cases, tau_sel)
        res["decks"][name] = d
        print(f"{name}: {len(cases)} cases, micro-F1 macro (tau 0.5) {d['f1_tau05']['macro']} {d['f1_tau05']['by_dataset']}"
              f"; tuned tau {tau_sel}: {d.get('f1_tau_tuned', {}).get('macro')}; ECE raw {d['calib_raw']['macro'].get('ece')}"
              f" -> T={t_sel} {d['calib_T']['macro'].get('ece')}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("METRICS_ML_OK", flush=True)


if __name__ == "__main__":
    main()
