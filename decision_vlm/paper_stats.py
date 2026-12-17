"""Paper statistics from saved holdout predictions. CPU only, no model calls.

  python -m decision_vlm.paper_stats --root <dir with run folders> --out <results dir> [--n 5000] [--seed 0]

<root> holds copies of the run folders (dvlm_* with final/ or preds/, metrics_*.json) and the generative baseline's (arm A)
multi-label holdout predictions (gen_ml_s*/predictions_holdout.json, read-only copies).

1. Seed-aware paired bootstrap of holdout cls macro BA. Each replicate draws the test questions per dataset with
   replacement (the same draw for every run) and, for each arm, draws its seeds with replacement; the arm value is
   the mean macro BA over the drawn seeds. So the interval covers question sampling and seed-to-seed training noise
   (an arm with one seed contributes no seed noise: its interval is too narrow, and is flagged).
2. The same for multi-label holdout micro-F1 (tau 0.5 on raw P(yes), >= 1 label; arm A = its generated answers).
3. Selective prediction, cls: confidence = top softmax probability at the run's valpub T (selected on valpub, never
   on holdout). Per dataset: AUROC of confidence for correct vs wrong, AURC (area under the risk-coverage curve,
   risk = error rate among accepted questions; lower is better), accuracy at 100 / 80 / 50 % coverage. Macro over
   datasets. Paired bootstrap (questions + seeds) for AURC differences.
   Multi-label: AUROC of P(yes) per dataset (all label decisions of the dataset pooled). Arm A has no probabilities.

Metric definitions are the FLARE scorer's (flare_eval/evaluation.py). For speed the bootstrap uses vectorised versions;
`verify()` checks them against the FLARE scorer's functions on every run's full holdout before anything is computed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flare_eval"))
import evaluation as E  # noqa: E402  (FLARE scorer, unchanged)

from decision_vlm.multilabel import answer_string, decide  # noqa: E402

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

CLS_ARMS = {
    "A'": ["dvlm_Aprime_s1337", "dvlm_Aprime_s2026", "dvlm_Aprime_s42"],
    "B": ["dvlm_B_lr1e-4_s1337_ep3"],
    "C": ["dvlm_C_lr1e-4_s1337_ep3"],
    "E": ["dvlm_E_lr1e-4_s1337_ep3"],
    "D": ["dvlm_D_lr1e-4_s1337_ep3"],
    "B4": [f"dvlm_B4_lr1e-4_s{s}_ep3" for s in (1337, 2026, 42)],
    "F": [f"dvlm_F_lr1e-4_s{s}_ep3" for s in (1337, 2026, 42)],
}
CLS_PAIRS = [("F", "B4"), ("C", "B"), ("E", "B"), ("B", "A'"), ("C", "A'"), ("F", "A'"), ("B4", "A'"), ("D", "A'")]
ML_ARMS = {
    "A": [f"gen_ml_s{s}" for s in (1337, 2026, 42)],
    "C-ML": ["dvlm_Cml_lr1e-4_s1337_ep3"],
    "B4-ML": [f"dvlm_B4ml_lr1e-4_s{s}_ep3" for s in (1337, 2026, 42)],
    "F-ML": [f"dvlm_Fml_lr1e-4_s{s}_ep3" for s in (1337, 2026, 42)],
}
ML_PAIRS = [("F-ML", "B4-ML"), ("B4-ML", "A"), ("F-ML", "A"), ("C-ML", "A"), ("C-ML", "B4-ML")]
SEL_PAIRS = [("B", "A'"), ("C", "A'"), ("B4", "A'"), ("F", "A'"), ("F", "B4"), ("C", "B")]
COVERAGES = (1.0, 0.8, 0.5)


def norm(s):
    return str(s).strip().lower() if s is not None else ""


def softmax(z, t):
    z = np.asarray(z, float) / t
    e = np.exp(z - z.max())
    return e / e.sum()


# ---------------------------------------------------------------- loading

def cls_file(root, run):
    for sub in ("final", "preds"):
        p = root / run / sub / "holdout.preds.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError(run)


def load_cls(root, run):
    rows = [json.loads(l) for l in open(cls_file(root, run), encoding="utf-8") if l.strip()]
    t = json.load(open(root / run / "metrics_final.json"))["selection"]["T"]
    out = {}
    for r in rows:
        assert r["id"] not in out, f"duplicate id in {run}"
        k = int(np.argmax(r["logits"]))
        out[r["id"]] = {"dataset": r["dataset"], "gold": norm(r["gold_answer"]), "pred": norm(r["answers"][k]),
                        "conf": float(softmax(r["logits"], t).max())}
    return out, t


def load_ml(root, run):
    out = {}
    if run.startswith("gen_"):  # arm A (generative baseline): generated answer strings
        for r in json.load(open(root / run / "predictions_holdout.json", encoding="utf-8")):
            out[r["id"]] = {"dataset": r["dataset"], "pred": r["Answer"], "gold": r["gt_answer"], "py": None}
        return out
    for l in open(root / run / "final" / "holdout.preds.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        c = json.loads(l)
        py = [1 / (1 + math.exp(-z)) for z in c["z"]]
        out[c["id"]] = {"dataset": c["dataset"], "pred": answer_string(c["labels"], decide(py, 0.5), c["sep"]),
                        "gold": c["gold_answer"], "py": py, "gold_idx": set(c["gold"])}
    return out


# ---------------------------------------------------------------- fast metrics (checked against the FLARE scorer in verify)

def ml_counts(pred, gt):
    """Per-case (tp, fp, fn) exactly as the FLARE scorer's calculate_multilabel_metrics counts them (same parsing)."""
    pred = re.sub(r"</?think>", "", pred)
    p = {x.strip().lower() for x in re.split(r"[;,]", pred) if x.strip()}
    g = {x.strip().lower() for x in re.split(r"[;,]", gt) if x.strip()}
    return len(p & g), len(p - g), len(g - p)


def ba_fast(gold_k, correct, idx):
    g, c = gold_k[idx], correct[idx]
    n = np.bincount(g, minlength=gold_k.max() + 1)
    h = np.bincount(g, weights=c, minlength=gold_k.max() + 1)
    m = n > 0
    return float((h[m] / n[m]).mean())


def f1_fast(cnt, idx):
    tp, fp, fn = cnt[idx].sum(0)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def aurc(conf, correct, idx):
    c, y = conf[idx], correct[idx]
    o = np.argsort(-c, kind="stable")
    err = np.cumsum(1 - y[o]) / np.arange(1, len(o) + 1)
    return float(err.mean())


def acc_at(conf, correct, cov):
    o = np.argsort(-conf, kind="stable")
    k = max(1, int(round(cov * len(o))))
    return float(correct[o[:k]].mean())


# ---------------------------------------------------------------- data assembly

class Cls:
    def __init__(self, root):
        self.runs, self.T = {}, {}
        for arm, runs in CLS_ARMS.items():
            for run in runs:
                self.runs[run], self.T[run] = load_cls(root, run)
        ids = sorted(next(iter(self.runs.values())))
        for run, d in self.runs.items():
            assert sorted(d) == ids, f"{run} is not on the same holdout rows"
        base = self.runs[CLS_ARMS["A'"][0]]
        self.dss = sorted({base[i]["dataset"] for i in ids})
        self.idx = {ds: [i for i in ids if base[i]["dataset"] == ds] for ds in self.dss}
        for run, d in self.runs.items():
            assert all(d[i]["gold"] == base[i]["gold"] for i in ids), f"{run}: gold differs"
        self.arr = {}
        for ds in self.dss:
            golds = sorted({base[i]["gold"] for i in self.idx[ds]})
            gk = np.array([golds.index(base[i]["gold"]) for i in self.idx[ds]])
            for run, d in self.runs.items():
                corr = np.array([float(d[i]["pred"] == d[i]["gold"]) for i in self.idx[ds]])
                conf = np.array([d[i]["conf"] for i in self.idx[ds]])
                self.arr[run, ds] = (gk, corr, conf)

    def macro(self, run, draw):
        return float(np.mean([ba_fast(self.arr[run, ds][0], self.arr[run, ds][1], draw[ds]) for ds in self.dss]))

    def macro_aurc(self, run, draw):
        return float(np.mean([aurc(self.arr[run, ds][2], self.arr[run, ds][1], draw[ds]) for ds in self.dss]))


class ML:
    def __init__(self, root):
        self.runs = {run: load_ml(root, run) for runs in ML_ARMS.values() for run in runs
                     if (root / run).exists()}
        self.missing = [run for runs in ML_ARMS.values() for run in runs if run not in self.runs]
        ids = sorted(next(iter(self.runs.values())))
        for run, d in self.runs.items():
            assert sorted(d) == ids, f"{run} is not on the same ML holdout cases"
        base = next(iter(self.runs.values()))
        self.dss = sorted({base[i]["dataset"] for i in ids})
        self.idx = {ds: [i for i in ids if base[i]["dataset"] == ds] for ds in self.dss}
        self.cnt = {(run, ds): np.array([ml_counts(d[i]["pred"], d[i]["gold"]) for i in self.idx[ds]])
                    for run, d in self.runs.items() for ds in self.dss}

    def macro(self, run, draw):
        return float(np.mean([f1_fast(self.cnt[run, ds], draw[ds]) for ds in self.dss]))


def verify(cls, ml):
    """Fast metrics == the FLARE scorer's on every run's full holdout (and on one random resample per run)."""
    rng = np.random.default_rng(123)
    for run, d in cls.runs.items():
        for ds in cls.dss:
            ids = cls.idx[ds]
            n = len(ids)
            for idx in (np.arange(n), rng.integers(0, n, n)):
                ref = E.calculate_classification_metrics([d[ids[i]]["pred"] for i in idx],
                                                          [d[ids[i]]["gold"] for i in idx])["balanced_accuracy"]
                fast = ba_fast(cls.arr[run, ds][0], cls.arr[run, ds][1], idx)
                assert abs(ref - fast) < 1e-9, (run, ds, ref, fast)
    for run, d in ml.runs.items():
        for ds in ml.dss:
            ids = ml.idx[ds]
            n = len(ids)
            for idx in (np.arange(n), rng.integers(0, n, n)):
                ref = E.calculate_multilabel_metrics([d[ids[i]]["pred"] for i in idx],
                                                      [d[ids[i]]["gold"] for i in idx])["f1_score"]
                fast = f1_fast(ml.cnt[run, ds], idx)
                assert abs(ref - fast) < 1e-9, (run, ds, ref, fast)
    return True


# ---------------------------------------------------------------- bootstrap

def seed_bootstrap(obj, arms, pairs, n, seed, value):
    """value(run, draw) -> metric. Returns per-arm point/CI and per-pair diff/CI over questions + seeds."""
    rng = np.random.default_rng(seed)
    full = {ds: np.arange(len(obj.idx[ds])) for ds in obj.dss}
    present = {a: [r for r in runs if r in obj.runs] for a, runs in arms.items()}
    point = {a: [value(r, full) for r in present[a]] for a in arms}
    reps = {a: [] for a in arms}
    for _ in range(n):
        draw = {ds: rng.integers(0, len(obj.idx[ds]), len(obj.idx[ds])) for ds in obj.dss}
        cache = {}
        for a in arms:
            pick = rng.choice(len(present[a]), len(present[a]), replace=True)
            vals = []
            for j in pick:
                r = present[a][j]
                if r not in cache:
                    cache[r] = value(r, draw)
                vals.append(cache[r])
            reps[a].append(float(np.mean(vals)))
    q = lambda xs: [round(float(np.quantile(xs, 0.025)), 4), round(float(np.quantile(xs, 0.975)), 4)]  # noqa: E731
    out_arms = {a: {"seeds": len(present[a]), "per_seed": [round(v, 4) for v in point[a]],
                    "mean": round(float(np.mean(point[a])), 4),
                    "seed_sd": round(float(np.std(point[a], ddof=1)), 4) if len(point[a]) > 1 else None,
                    "ci95": q(reps[a])} for a in arms}
    out_pairs = []
    for a, b in pairs:
        d = np.array(reps[a]) - np.array(reps[b])
        out_pairs.append({"a": a, "b": b, "seeds": [len(present[a]), len(present[b])],
                          "diff": round(out_arms[a]["mean"] - out_arms[b]["mean"], 4), "ci95": q(d),
                          "p_a_gt_b": round(float((d > 0).mean()), 4),
                          "p_two_sided": round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4),
                          "single_seed_arm": min(len(present[a]), len(present[b])) == 1})
    return {"arms": out_arms, "pairs": out_pairs}


# ---------------------------------------------------------------- selective prediction tables

def selective_cls(cls):
    per_run = {}
    for run in cls.runs:
        rows = {}
        for ds in cls.dss:
            gk, corr, conf = cls.arr[run, ds]
            au = roc_auc_score(corr, conf) if 0 < corr.sum() < len(corr) else None
            rows[ds] = {"n": len(corr), "auroc": None if au is None else round(au, 4),
                        "aurc": round(aurc(conf, corr, np.arange(len(corr))), 4),
                        **{f"acc@{int(c * 100)}": round(acc_at(conf, corr, c), 4) for c in COVERAGES}}
        keys = [k for k in next(iter(rows.values())) if k != "n"]
        macro = {k: round(float(np.mean([r[k] for r in rows.values() if r[k] is not None])), 4) for k in keys}
        per_run[run] = {"T": cls.T[run], "by_dataset": rows, "macro": macro}
    per_arm = {}
    for arm, runs in CLS_ARMS.items():
        ms = [per_run[r]["macro"] for r in runs]
        per_arm[arm] = {k: {"mean": round(float(np.mean([m[k] for m in ms])), 4),
                            "sd": round(float(np.std([m[k] for m in ms], ddof=1)), 4) if len(ms) > 1 else None}
                        for k in ms[0]}
        per_arm[arm]["by_dataset_mean"] = {
            ds: {k: round(float(np.mean([per_run[r]["by_dataset"][ds][k] for r in runs
                                         if per_run[r]["by_dataset"][ds][k] is not None])), 4)
                 for k in ("auroc", "aurc", "acc@100", "acc@50")} for ds in cls.dss}
    return {"per_run": per_run, "per_arm": per_arm}


def auroc_ml(ml):
    out = {}
    for arm, runs in ML_ARMS.items():
        vals = []
        for run in runs:
            if run not in ml.runs or next(iter(ml.runs[run].values()))["py"] is None:
                continue
            d = ml.runs[run]
            per = {}
            for ds in ml.dss:
                ys, ps = [], []
                for i in ml.idx[ds]:
                    for j, p in enumerate(d[i]["py"]):
                        ps.append(p)
                        ys.append(int(j in d[i]["gold_idx"]))
                per[ds] = round(float(roc_auc_score(ys, ps)), 4)
            vals.append({"run": run, "by_dataset": per, "macro": round(float(np.mean(list(per.values()))), 4)})
        if vals:
            out[arm] = {"runs": vals, "macro_mean": round(float(np.mean([v["macro"] for v in vals])), 4)}
    return out


# ---------------------------------------------------------------- report

def fmt_ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def report(res):
    L = ["# Paper statistics (holdout), generated by `python -m decision_vlm.paper_stats`", "",
         f"Replicates {res['n']} (rng seed {res['seed']}); intervals resample test questions per dataset AND seeds.",
         "Arms with one seed get no seed noise: their intervals are too narrow (marked *).", ""]
    for name, key, metric in (("Classification, macro BA", "cls_ba", "BA"),
                              ("Multi-label, macro micro-F1 (tau 0.5)", "ml_f1", "F1")):
        b = res[key]
        L += [f"## {name}", "", f"| Arm | Seeds | Per seed | Mean | Seed SD | 95% CI |", "|---|---:|---|---:|---:|---|"]
        for a, v in b["arms"].items():
            star = "*" if v["seeds"] == 1 else ""
            sd = "" if v["seed_sd"] is None else f"{v['seed_sd']:.3f}"
            per = " / ".join(f"{x:.3f}" for x in v["per_seed"])
            L.append(f"| {a} | {v['seeds']} | {per} | {v['mean']:.3f} | {sd} | "
                     f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]{star} |")
        L += ["", f"| {metric} difference | Diff | 95% CI | P(first > second) | two-sided p |", "|---|---:|---|---:|---:|"]
        for p in b["pairs"]:
            star = "*" if p["single_seed_arm"] else ""
            L.append(f"| {p['a']} − {p['b']} ({p['seeds'][0]} vs {p['seeds'][1]} seeds){star} | {p['diff']:+.3f} | "
                     f"{fmt_ci(p['ci95'])} | {p['p_a_gt_b']:.2f} | {p['p_two_sided']:.2f} |")
        L.append("")
    s = res["selective_cls"]["per_arm"]
    L += ["## Selective prediction, classification (confidence = top probability at valpub T)", "",
          "AUROC: does confidence separate right from wrong answers (0.5 = no). AURC: mean error rate over all "
          "coverage levels when the least-confident questions are dropped first (lower = better). acc@k: accuracy "
          "on the k% most confident questions. Macro over 10 datasets; mean ± SD over seeds.", "",
          "| Arm | AUROC | AURC | acc@100 | acc@80 | acc@50 |", "|---|---:|---:|---:|---:|---:|"]
    for a, v in s.items():
        cell = lambda k: f"{v[k]['mean']:.3f}" + (f" ± {v[k]['sd']:.3f}" if v[k]["sd"] is not None else "")  # noqa
        L.append(f"| {a} | {cell('auroc')} | {cell('aurc')} | {cell('acc@100')} | {cell('acc@80')} | {cell('acc@50')} |")
    b = res["selective_aurc"]
    L += ["", "| AURC difference (negative = first is better) | Diff | 95% CI | two-sided p |", "|---|---:|---|---:|"]
    for p in b["pairs"]:
        star = "*" if p["single_seed_arm"] else ""
        L.append(f"| {p['a']} − {p['b']}{star} | {p['diff']:+.4f} | {fmt_ci(p['ci95'])} | {p['p_two_sided']:.2f} |")
    dss = list(next(iter(s.values()))["by_dataset_mean"])
    L += ["", "Per dataset, AUROC (seed mean):", "", "| Dataset | " + " | ".join(s) + " |",
          "|---|" + "---:|" * len(s)]
    for ds in dss:
        L.append(f"| {ds} | " + " | ".join(f"{s[a]['by_dataset_mean'][ds]['auroc']:.3f}" for a in s) + " |")
    L += ["", "Per dataset, accuracy at 100% → 50% coverage (seed mean):", "", "| Dataset | " + " | ".join(s) + " |",
          "|---|" + "---:|" * len(s)]
    for ds in dss:
        L.append(f"| {ds} | " + " | ".join(f"{s[a]['by_dataset_mean'][ds]['acc@100']:.2f} → "
                                          f"{s[a]['by_dataset_mean'][ds]['acc@50']:.2f}" for a in s) + " |")
    m = res["ml_auroc"]
    L += ["", "## Multi-label: AUROC of P(yes) over all label decisions (arm A has no probabilities)", "",
          "| Arm | Runs | Macro AUROC | Per dataset (first run) |", "|---|---:|---:|---|"]
    for a, v in m.items():
        L.append(f"| {a} | {len(v['runs'])} | {v['macro_mean']:.3f} | {v['runs'][0]['by_dataset']} |")
    c = res["calibration"]
    L += ["", "## Calibration per dataset (from each run's saved metrics; seed mean)", "",
          "Classification: top-label ECE, raw → at valpub T. Macro row = macro over datasets.", "",
          "| Dataset | " + " | ".join(c["cls"]) + " |", "|---|" + "---:|" * len(c["cls"])]
    for ds in list(next(iter(c["cls"].values())))[:-1] + ["macro"]:
        L.append(f"| {ds} | " + " | ".join(f"{v[ds]['ece_raw']:.3f} → {v[ds]['ece_T']:.3f}" for v in c["cls"].values())
                 + " |")
    L += ["", "Multi-label: per-label yes/no ECE, Brier, NLL at valpub T (raw ECE in brackets).", "",
          "| Arm | Dataset | ECE at T (raw) | Brier | NLL |", "|---|---|---:|---:|---:|"]
    for a, v in c["ml"].items():
        for ds, m in v.items():
            L.append(f"| {a} | {ds} | {m['ece_T']:.3f} ({m['ece_raw']:.3f}) | {m['brier_T']:.3f} | {m['nll_T']:.3f} |")
    if res["ml_missing"]:
        L += ["", f"Not yet available (excluded): {', '.join(res['ml_missing'])}"]
    return "\n".join(L) + "\n"


def calibration_tables(root):
    """Per-dataset calibration as already computed by decision_vlm.metrics / decision_vlm.metrics_ml (no recomputation)."""
    cls = {}
    for arm, runs in CLS_ARMS.items():
        ms = [json.load(open(root / r / "metrics_final.json"))["decks"]["holdout"] for r in runs]
        dss = list(ms[0]["calib_raw"]["by_dataset"]) + ["macro"]
        get = lambda m, k, ds: (m[k]["macro"]["ece"] if ds == "macro" else m[k]["by_dataset"][ds]["ece"])  # noqa
        cls[arm] = {ds: {"ece_raw": float(np.mean([get(m, "calib_raw", ds) for m in ms])),
                         "ece_T": float(np.mean([get(m, "calib_T", ds) for m in ms]))} for ds in dss}
    ml = {}
    for arm, runs in ML_ARMS.items():
        ms = [json.load(open(root / r / "metrics_ml_final.json"))["decks"]["holdout"] for r in runs
              if (root / r / "metrics_ml_final.json").exists()]
        if not ms:
            continue
        ml[arm] = {ds: {"ece_raw": float(np.mean([m["calib_raw"]["by_dataset"][ds]["ece"] for m in ms])),
                        "ece_T": float(np.mean([m["calib_T"]["by_dataset"][ds]["ece"] for m in ms])),
                        "brier_T": float(np.mean([m["calib_T"]["by_dataset"][ds]["brier"] for m in ms])),
                        "nll_T": float(np.mean([m["calib_T"]["by_dataset"][ds]["nll"] for m in ms]))}
                   for ds in ms[0]["calib_T"]["by_dataset"]}
    return {"cls": cls, "ml": ml}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    x = ap.parse_args()
    cls, ml = Cls(x.root), ML(x.root)
    verify(cls, ml)
    print("VERIFY_OK: fast BA and micro-F1 equal the FLARE scorer's on every run (full + one resample)", flush=True)
    res = {"n": x.n, "seed": x.seed, "ml_missing": ml.missing,
           "cls_ba": seed_bootstrap(cls, CLS_ARMS, CLS_PAIRS, x.n, x.seed, cls.macro),
           "ml_f1": seed_bootstrap(ml, {a: r for a, r in ML_ARMS.items()}, ML_PAIRS, x.n, x.seed, ml.macro),
           "selective_cls": selective_cls(cls),
           "selective_aurc": seed_bootstrap(cls, CLS_ARMS, SEL_PAIRS, x.n, x.seed, cls.macro_aurc),
           "ml_auroc": auroc_ml(ml), "calibration": calibration_tables(x.root)}
    x.out.mkdir(parents=True, exist_ok=True)
    (x.out / "paper_stats.json").write_text(json.dumps(res, indent=1))
    (x.out / "paper_stats.md").write_text(report(res), encoding="utf-8")
    print((x.out / "paper_stats.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())
    print("PAPER_STATS_OK", flush=True)


if __name__ == "__main__":
    main()
