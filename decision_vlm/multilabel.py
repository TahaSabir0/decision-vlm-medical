"""FLARE multi-label question -> one yes/no decision per label, and back to the scorer's answer string.
Pure Python, no dependencies.

Two datasets (survey of the internal holdout):
  chestdr     "<stem> Select all that apply from the following: L1, L2, ..., Normal"   (20 labels, ", ")
  periapical  "<stem> Select all that apply from the following, separate multiple selections with a semicolon:
               L1; L2; ...; Endodontic Treatment, Restorative Treatment, and Complications."  (7 labels, "; ")
The stem can be empty (some chestdr rows start with "Select all..."). Gold answers list the labels with the same
separator. One periapical label contains commas: the scorer (evaluation.calculate_multilabel_metrics) splits on
[;,], so that label counts as three tokens on both sides; we only ever emit whole labels, so this is the
scorer's convention applied equally to every arm.

Decision format (starting.md's "one yes/no per label, sharing a prefill"): each (case, label) is one native yes/no
question (type "noul" in both OneJev and Perplexity's runtime), "Does this finding apply: <label>?". The images and
the original question (stem + full label list) form the shared state, so a case is encoded once and its K label
questions are short branches off it (decision_vlm.packed: one sequence per case). Trained with the arm's recipe (CE + Brier
over the 2 answers = a calibrated P(label applies)).
Readout: a label is predicted when P(yes) >= tau; if no label passes, the single most probable label is emitted
(every gold set is non-empty). tau = 0.5 is the fixed headline rule; a valpub-tuned tau is a secondary row.
Deck rows stay one per (case, label), consecutive per case, so a row also renders on its own (the per-question
reference the packed path is checked against).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MARK = re.compile(r"Select all that apply from the following(?P<hdr>[^:]*):", re.IGNORECASE)
YES, NO = "yes", "no"  # OneJev noul labels


@dataclass
class MLParsed:
    stem: str
    labels: list[str]     # in the question's order
    sep: str              # "; " or ", " (what the deck's gold answers use)
    gold: list[int]       # indices of gold labels (sorted)


def parse_question(question: str) -> tuple[str, list[str], str]:
    """(stem, labels, sep). Raises if there is no 'Select all that apply' list."""
    m = MARK.search(question)
    if not m:
        raise ValueError(f"no 'Select all that apply' list in {question!r}")
    semi = "semicolon" in m.group("hdr").lower()
    body = question[m.end():].strip()
    body = re.sub(r"\.\s*$", "", body).strip()
    parts = [p.strip() for p in body.split(";" if semi else ",")]
    if any(not p for p in parts) or len(parts) < 2:
        raise ValueError(f"bad label list in {question!r}")
    if len({p.lower() for p in parts}) != len(parts):
        raise ValueError(f"duplicate labels in {question!r}")
    stem = re.sub(r"^Question:\s*", "", question[:m.start()].strip()).strip()
    return stem, parts, "; " if semi else ", "


def parse(question: str, answer: str) -> MLParsed:
    """Parse one FLARE multi-label question and its gold answer. Raises if a gold label is not in the list."""
    stem, labels, sep = parse_question(question)
    low = [l.lower() for l in labels]
    golds = [g.strip() for g in str(answer).split(sep.strip()) if g.strip()]
    if not golds:
        raise ValueError(f"empty gold answer {answer!r}")
    idx = []
    for g in golds:
        if g.lower() not in low:
            raise ValueError(f"gold label {g!r} not in {labels}")
        idx.append(low.index(g.lower()))
    if len(set(idx)) != len(idx):
        raise ValueError(f"duplicate gold labels in {answer!r}")
    return MLParsed(stem=stem, labels=labels, sep=sep, gold=sorted(idx))


def binary_instructions(label: str) -> str:
    """The yes/no question for one label (the original question with the label list is in the shared state)."""
    return f"Does this finding apply: {label}?"


def answer_string(labels: list[str], chosen: list[int], sep: str) -> str:
    """Scorer answer: chosen labels in the question's order, joined with the deck's separator."""
    return sep.join(labels[i] for i in sorted(set(chosen)))


def decide(p_yes: list[float], tau: float) -> list[int]:
    """Labels with P(yes) >= tau; at least one (the most probable) since every gold set is non-empty."""
    chosen = [i for i, p in enumerate(p_yes) if p >= tau]
    return chosen or [max(range(len(p_yes)), key=p_yes.__getitem__)]


def to_binary_rows(rec: dict, media: list[dict], split: str, image_state: str) -> list[dict]:
    """Source deck multi-label row -> one noul row per label (ids '<case>#L<j>'). `image_state` = the image markers
    (decision_vlm.options.state_text); the state is markers + the original question. meta.context = the question alone (the
    state Perplexity's runtime gets, whose images are passed separately)."""
    p = parse(rec["question"], rec["answer"])
    context = rec["question"].strip()
    rows = []
    for j, lab in enumerate(p.labels):
        rows.append({
            "id": f"{rec['id']}#L{j:02d}",
            "source": rec["dataset"],
            "task": "multi-label classification",
            "split": split,
            "state": f"{image_state}\n\n{context}",
            "question": {"type": "noul", "instructions": binary_instructions(lab)},
            "target": {YES if j in p.gold else NO: 1.0},
            "media": media,
            "meta": {"dataset": rec["dataset"], "case_id": rec["id"], "label": lab, "label_index": j,
                     "n_labels": len(p.labels), "labels": p.labels, "sep": p.sep,
                     "context": context, "gold_answer": str(rec["answer"]),
                     "image_group": rec.get("image_group"), "question": rec["question"]},
        })
    return rows
