"""Metrics for one run's saved logits (decision_vlm.score / decision_vlm.score_aprime output). CPU only.

Selection happens on validation-public only (PLAN.md):
  * temperature T: one global scalar, minimising NLL on valpub (log-spaced grid);
  * headline BA is plain argmax. Prior correction (argmax of log p - log prior(train), the prior being the
    gold frequency per dataset and option set in A's training deck) is reported as a secondary row only:
    valpub covers 6 of 10 datasets and cannot choose it safely.
Then each other deck is reported with the chosen T and tau, plus diagnostics:
  * balanced accuracy from the FLARE scorer (flare_eval/score_single.py) for tau = 0 and 1;
  * calibration per dataset and macro: top-label ECE (10 equal-width bins), multiclass Brier, NLL, at T = 1
    (raw) and at the valpub T;
  * holdout 2-fold cross-fitted T (fit on one half by id hash, apply to the other), as a check that also
    covers the four datasets valpub lacks.

  python -m decision_vlm.metrics --preds_dir <run>/preds --priors $WORKDIR/data/priors.json --out <run>/metrics.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCORER = Path(__file__).resolve().parents[1] / "flare_eval" / "score_single.py"
T_GRID = [round(math.exp(math.log(0.2) + i * (math.log(20) - math.log(0.2)) / 200), 5) for i in range(201)]


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def softmax(xs, t=1.0):
    m = max(x / t for x in xs)
    e = [math.exp(x / t - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def prior_key(row):
    return row["dataset"] + "|" + "|".join(sorted(l.lower() for l in row["labels"]))


def log_prior(row, priors):
    counts = priors.get(prior_key(row))
    if not counts:
        return [0.0] * len(row["labels"])  # option set unseen in training: no correction
    tot = sum(counts.values()) + 0.5 * len(row["labels"])
    return [math.log((counts.get(l.lower(), 0) + 0.5) / tot) for l in row["labels"]]


def predict(row, t, tau, priors):
    p = softmax(row["logits"], t)
    lp = log_prior(row, priors) if tau else [0.0] * len(p)
    s = [math.log(max(x, 1e-12)) - tau * q for x, q in zip(p, lp)]
    return max(range(len(s)), key=s.__getitem__)


def nll(rows, t):
    return sum(-math.log(max(softmax(r["logits"], t)[r["gold"]], 1e-12)) for r in rows) / max(len(rows), 1)


def fit_t(rows):
    return min(T_GRID, key=lambda t: nll(rows, t)) if rows else 1.0


def calib(rows, t):
    """Per-dataset ECE / Brier / NLL, and their macro over datasets."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    out = {}
    for ds, rs in sorted(by.items()):
        bins = [[] for _ in range(10)]
        brier = ll = 0.0
        for r in rs:
            p = softmax(r["logits"], t)
            k = max(range(len(p)), key=p.__getitem__)
            bins[min(9, int(p[k] * 10))].append((p[k], int(k == r["gold"])))
            brier += sum((x - (1.0 if i == r["gold"] else 0.0)) ** 2 for i, x in enumerate(p))
            ll += -math.log(max(p[r["gold"]], 1e-12))
        n = len(rs)
        ece = sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(o for _, o in b) / len(b)) for b in bins if b)
        out[ds] = {"n": n, "ece": round(ece, 4), "brier": round(brier / n, 4), "nll": round(ll / n, 4)}
    macro = {m: round(sum(v[m] for v in out.values()) / len(out), 4) for m in ("ece", "brier", "nll")} if out else {}
    return {"by_dataset": out, "macro": macro}


def flare_ba(rows, t, tau, priors):
    """Balanced accuracy per dataset and the cls macro, from the FLARE scorer, on the mapped answer strings."""
    preds = [{"TaskType": "classification", "dataset": r["dataset"], "gt_answer": r["gold_answer"],
              "Answer": r["answers"][predict(r, t, tau, priors)]} for r in rows]
    with tempfile.TemporaryDirectory() as d:
        pf, mf = os.path.join(d, "p.json"), os.path.join(d, "m.json")
        json.dump(preds, open(pf, "w"))
        subprocess.run([sys.executable, str(SCORER), "--pred_file", pf, "--out_file", mf], check=True,
                       stdout=subprocess.DEVNULL)
        m = json.load(open(mf))
    per = {k.split("/", 1)[1]: round(v["balanced_accuracy"], 4) for k, v in m["by_task_dataset"].items()}
    return {"macro": m["task_macro"].get("classification"), "by_dataset": per,
            "malformed": m["malformed_counts"].get("classification", 0)}


def half(row_id):
    return int(hashlib.md5(str(row_id).encode()).hexdigest(), 16) % 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", default="valpub", help="deck name used for selection")
    a = ap.parse_args()
    priors = json.load(open(a.priors))
    decks = {p.name.split(".preds")[0]: load(p) for p in sorted(Path(a.preds_dir).glob("*.preds.jsonl"))}
    res = {"preds_dir": a.preds_dir, "decks": {}}

    sel = decks.get(a.select)
    if sel:
        t_sel = fit_t(sel)
        ba0, ba1 = flare_ba(sel, t_sel, 0, priors), flare_ba(sel, t_sel, 1, priors)
        # Headline BA is always plain argmax: valpub lacks 4 datasets, so it cannot choose
        # prior correction safely (A': fundus -0.21 unseen). Prior-corrected BA stays a secondary row.
        tau = 0
        res["selection"] = {"deck": a.select, "T": t_sel, "tau": tau, "headline": "argmax",
                            "ba_macro_tau0": ba0["macro"], "ba_macro_tau1": ba1["macro"]}
    else:
        t_sel, tau = 1.0, 0
        res["selection"] = {"deck": None, "T": 1.0, "tau": 0, "headline": "argmax",
                            "note": f"no {a.select} deck: T=1"}

    for name, rows in decks.items():
        d = {"n": len(rows),
             "ba_tau0": flare_ba(rows, 1.0, 0, priors), "ba_tau1": flare_ba(rows, t_sel, 1, priors),
             "calib_raw": calib(rows, 1.0), "calib_T": calib(rows, t_sel)}
        d["ba_selected"] = d["ba_tau0"]  # headline: argmax
        if name != a.select:
            halves = [[r for r in rows if half(r["id"]) == h] for h in (0, 1)]
            crossed = []
            for h in (0, 1):
                t_h = fit_t(halves[1 - h])
                for r in halves[h]:
                    crossed.append({**r, "logits": [x / t_h for x in r["logits"]]})
            d["calib_crossfit"] = calib(crossed, 1.0)
            d["crossfit_T"] = [fit_t(halves[1]), fit_t(halves[0])]
        res["decks"][name] = d
        print(f"{name}: n {len(rows)} BA(tau={tau}) {d['ba_selected']['macro']}  "
              f"ECE raw {d['calib_raw']['macro'].get('ece')} -> T={t_sel} {d['calib_T']['macro'].get('ece')}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("METRICS_OK", flush=True)


if __name__ == "__main__":
    main()
