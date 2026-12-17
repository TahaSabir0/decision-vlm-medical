"""Draw every README figure from results/summary.json and results/paper_stats.json. CPU only.

  python -m decision_vlm.make_figures [--results results] [--out results/figures]

Each figure is written twice (light and dark, PNG + SVG) so the README can follow GitHub's theme.
Colour encodes the training setup, never the rank:
  generative (orange)              Qwen3.5-9B fine-tuned to generate the answer text
  decision, plain base (blue)      a plain Qwen3.5 base fine-tuned with a decision readout
  decision, decision-pre-trained   (aqua) a model already pre-trained as a decision model, same fine-tune
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#e6e6e6",
              "gen": "#f47230", "plain": "#257de0", "pre": "#00b894", "ref": "#9c9c9c"},
    "dark": {"surface": "#0d1117", "text": "#efefef", "text2": "#9c9c9c", "grid": "#2a2f36",
             "gen": "#e76624", "plain": "#338ced", "pre": "#00a888", "ref": "#6b6b6b"},
}
FAMILY = {"A'": "gen", "A": "gen", "B": "plain", "B4": "plain", "B4-ML": "plain",
          "C": "pre", "E": "pre", "F": "pre", "D": "pre", "C-ML": "pre", "F-ML": "pre"}
FAMILY_NAME = {"gen": "Generative (answer text)", "plain": "Decision readout, plain base",
               "pre": "Decision readout, decision-pre-trained"}
SHORT = {"A'": "Qwen3.5-9B gen.", "A": "Qwen3.5-9B gen.", "B": "Qwen3.5-9B", "C": "elephant-1 9B",
         "E": "Valen-Decision 9B", "B4": "Qwen3.5-4B", "F": "pplx-flash 4B", "D": "d1-2B",
         "C-ML": "elephant-1 9B", "B4-ML": "Qwen3.5-4B", "F-ML": "pplx-flash 4B"}


def style(th):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10.5, "axes.facecolor": th["surface"], "figure.facecolor": th["surface"],
        "savefig.facecolor": th["surface"], "text.color": th["text"], "axes.labelcolor": th["text2"],
        "xtick.color": th["text2"], "ytick.color": th["text2"], "axes.edgecolor": th["grid"],
        "axes.linewidth": 1.0, "grid.color": th["grid"], "grid.linewidth": 1.0, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlecolor": th["text"], "legend.frameon": False,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True})


def legend(ax, th, fams, loc="lower right", **kw):
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc=th[f], mec=th["surface"], mew=2) for f in fams]
    ax.legend(hs, [FAMILY_NAME[f] for f in fams], loc=loc, labelcolor=th["text"], handletextpad=0.3, **kw)


def fig_legend(fig, th, fams, y=-0.04):
    hs = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc=th[f], mec=th["surface"], mew=2) for f in fams]
    fig.legend(hs, [FAMILY_NAME[f] for f in fams], loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(fams),
               labelcolor=th["text"], handletextpad=0.3, fontsize=9)


def save(fig, out, name, mode):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}_{mode}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def dot(ax, x, y, th, color, size=9, z=3):
    ax.plot(x, y, "o", ms=size, mfc=color, mec=th["surface"], mew=2, zorder=z)


# ---------------------------------------------------------------- figures

def fig_zero_shot(S, P, th, out, mode):
    """Slope chart: zero-shot BA (devselect) -> fine-tuned holdout BA, same five decision models."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    zs = S["zero_shot"]
    cls = P["cls_ba"]["arms"]
    ys = []
    for name, z in zs.items():
        arm = z["arm"]
        a, b = z["devselect_ba"], cls[arm]["mean"]
        c = th[FAMILY[arm]]
        ax.plot([0, 1], [a, b], color=c, lw=2, solid_capstyle="round", zorder=2)
        dot(ax, 0, a, th, c)
        dot(ax, 1, b, th, c)
        ys.append((name, a, b))
    # direct labels, nudged apart where they collide
    for side, idx, ha, dx in ((0, 1, "right", -0.04), (1, 2, "left", 0.04)):
        items = sorted(ys, key=lambda t: -t[idx])  # top down, pushing labels below their neighbour
        placed = []
        for name, *v in items:
            y = v[idx - 1]
            if placed and placed[-1] - y < 0.016:
                y = placed[-1] - 0.016
            placed.append(y)
            ax.text(side + dx, y, f"{name}  {v[idx - 1]:.3f}" if side else f"{v[idx - 1]:.3f}  {name}",
                    ha=ha, va="center", fontsize=9.5, color=th["text"])
    ax.set_xlim(-0.75, 1.75)
    ax.set_xticks([0, 1], ["Zero-shot\n(probe set, no training)", "After the same fine-tune\n(holdout)"])
    ax.set_ylabel("Balanced accuracy (macro over datasets)")
    ax.grid(axis="y")
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Zero-shot differences shrink to a narrow band after fine-tuning")
    legend(ax, th, ["plain", "pre"], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, out, "fig1_zero_shot_vs_finetuned", mode)


def fig_classification(S, P, th, out, mode):
    """Holdout macro BA per arm: mean, 95% CI (questions + seeds), individual seeds."""
    arms = ["A'", "B", "C", "E", "B4", "F", "D"]
    cls = P["cls_ba"]["arms"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, arm in enumerate(arms[::-1]):
        a = cls[arm]
        c = th[FAMILY[arm]]
        lo, hi = a["ci95"]
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2, alpha=0.55)
        for s in a["per_seed"]:
            ax.plot(s, i, "o", ms=4.5, mfc=th["surface"], mec=c, mew=1.5, zorder=3)
        dot(ax, a["mean"], i, th, c, z=4)
        n = a["seeds"]
        ax.text(hi + 0.004, i, f"{a['mean']:.3f}  ({n} seed{'s' if n > 1 else ''})", va="center",
                fontsize=9.5, color=th["text"])
    ax.set_yticks(range(len(arms)), [f"{SHORT[a]}" for a in arms[::-1]])
    ax.axvline(cls["A'"]["mean"], color=th["ref"], lw=1, zorder=1)
    ax.set_xlim(0.63, 0.83)
    ax.set_xlabel("Holdout balanced accuracy, macro over 10 datasets (1,689 questions)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_title("Single-label classification: every Qwen-based arm lands within 0.03")
    legend(ax, th, ["gen", "plain", "pre"], loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3,
           fontsize=9)
    save(fig, out, "fig2_classification", mode)


def fig_differences(S, P, th, out, mode):
    """Forest plot of paired, seed-aware bootstrap differences."""
    cls = [p for p in P["cls_ba"]["pairs"]]
    ml = [p for p in P["ml_f1"]["pairs"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, pairs, title, xl in ((axes[0], cls, "Classification (balanced accuracy)", "Difference in macro BA"),
                                 (axes[1], ml, "Multi-label (micro-F1)", "Difference in macro micro-F1")):
        for i, p in enumerate(pairs[::-1]):
            a, b = p["a"], p["b"]
            lo, hi = p["ci95"]
            resolved = lo > 0 or hi < 0
            c = th["text"] if resolved else th["ref"]
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
            dot(ax, p["diff"], i, th, c, size=8 if resolved else 7)
        ax.set_yticks(range(len(pairs)),
                      [f"{SHORT[p['a']]} − {SHORT[p['b']]}" + ("*" if p["single_seed_arm"] else "")
                       for p in pairs[::-1]], fontsize=9)
        ax.axvline(0, color=th["ref"], lw=1, zorder=1)
        ax.set_xlabel(xl)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=11)
    fig.suptitle("Paired differences with 95% bootstrap intervals (questions and seeds resampled); grey = interval includes zero",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=th["text"])
    fig.text(0.01, -0.02, "* an arm with one seed: its interval has no seed noise and is too narrow.",
             fontsize=9, color=th["text2"])
    fig.tight_layout()
    save(fig, out, "fig3_paired_differences", mode)


def fig_multilabel(S, P, th, out, mode):
    """Per-dataset micro-F1 for the multi-label arms."""
    arms = ["A", "C-ML", "B4-ML", "F-ML"]
    ds = ["chestdr", "periapical"]
    ml = S["multilabel"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    for ax, d in zip(axes, ds):
        for i, arm in enumerate(arms[::-1]):
            v = [s["holdout_f1_by_dataset"][d] for s in ml[arm]]
            c = th[FAMILY[arm]]
            for s in v:
                ax.plot(s, i, "o", ms=4.5, mfc=th["surface"], mec=c, mew=1.5, zorder=3)
            dot(ax, float(np.mean(v)), i, th, c, z=4)
            ax.text(max(v) + 0.006, i, f"{np.mean(v):.3f}", va="center", fontsize=9.5, color=th["text"])
        ax.set_title({"chestdr": "Chest X-ray findings (388 cases)",
                      "periapical": "Periapical dental findings (315 cases)"}[d], fontsize=11)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Holdout micro-F1")
    axes[0].set_yticks(range(len(arms)), [SHORT[a] for a in arms[::-1]])
    axes[0].set_xlim(0.54, 0.62)
    axes[1].set_xlim(0.64, 0.75)
    fig.suptitle("Multi-label: the decision readout's gain comes mostly from the dental set", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=th["text"])
    fig.tight_layout()
    fig_legend(fig, th, ["gen", "plain", "pre"], y=0.0)
    save(fig, out, "fig4_multilabel", mode)


def fig_calibration(S, P, th, out, mode):
    """Reliability (pooled 10 bins) raw vs after one temperature fitted on the selection set."""
    arms = ["A'", "B4", "F"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), sharey=True)
    for ax, key, title in ((axes[0], "raw", "Raw probabilities"),
                           (axes[1], "T", "After one temperature (fitted on validation)")):
        ax.plot([0, 1], [0, 1], color=th["ref"], lw=1, zorder=1)
        for arm in arms:
            b = [x for x in S["reliability"][arm][key] if x["n"] >= 20]
            c = th[FAMILY[arm]]
            ax.plot([x["conf"] for x in b], [x["acc"] for x in b], color=c, lw=2, zorder=2,
                    solid_capstyle="round", solid_joinstyle="round")
            for x in b:
                dot(ax, x["conf"], x["acc"], th, c, size=6.5)
        ece = {arm: np.mean([s["ece_raw" if key == "raw" else "ece_T"] for s in S["classification"][arm]])
               for arm in arms}
        txt = "\n".join(f"{SHORT[a]}: ECE {ece[a]:.3f}" for a in arms)
        ax.text(0.03, 0.97, txt, ha="left", va="top", fontsize=9, color=th["text"], transform=ax.transAxes)
        ax.set_xlim(0.15, 1.0)
        ax.set_ylim(0.15, 1.0)
        ax.set_aspect("equal")
        ax.grid()
        ax.set_xlabel("Confidence (top-option probability)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Calibration: all formats are overconfident, and one temperature fixes it", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=th["text"])
    fig.tight_layout()
    fig_legend(fig, th, ["gen", "plain", "pre"], y=-0.02)
    save(fig, out, "fig5_calibration", mode)


def fig_selective(S, P, th, out, mode):
    """Accuracy among the most confident questions vs coverage."""
    arms = ["A'", "B4", "F"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for arm in arms:
        cv = S["selective_curves"][arm]
        c = th[FAMILY[arm]]
        x = np.array(cv["coverage"])
        y = np.array(cv["accuracy"])
        m = x >= 0.2
        ax.plot(x[m], y[m], color=c, lw=2, solid_capstyle="round", zorder=2)
    for cov in (1.0, 0.5):
        k = f"acc@{int(cov * 100)}"
        v = np.mean([P["selective_cls"]["per_arm"][a][k]["mean"] for a in arms])
        ax.plot(cov, v, "o", ms=8, mfc=th["text2"], mec=th["surface"], mew=2, zorder=4)
        ax.annotate(f"{v:.2f} at {int(cov * 100)}% coverage", (cov, v), xytext=(10, -14) if cov == 1 else (-10, 10),
                    textcoords="offset points", ha="left" if cov == 1 else "right", fontsize=9.5, color=th["text"])
    ax.invert_xaxis()
    ax.set_xlabel("Coverage: share of questions answered (least confident dropped first)")
    ax.set_ylabel("Accuracy on answered questions\n(macro over datasets)")
    ax.grid()
    ax.set_title("Confidence ranks errors well, equally for every format")
    legend(ax, th, ["gen", "plain", "pre"], loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3,
           fontsize=9)
    save(fig, out, "fig6_selective_prediction", mode)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    a = ap.parse_args()
    S = json.load(open(a.results / "summary.json"))
    P = json.load(open(a.results / "paper_stats.json"))
    a.out.mkdir(parents=True, exist_ok=True)
    for mode, th in THEMES.items():
        style(th)
        for f in (fig_zero_shot, fig_classification, fig_differences, fig_multilabel, fig_calibration,
                  fig_selective):
            f(S, P, th, a.out, mode)
    print("FIGURES_OK", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
