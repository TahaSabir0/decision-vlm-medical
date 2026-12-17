"""FLARE cls question -> (stem, options, gold) and back. Pure Python, no dependencies.

Nine of the ten cls datasets write their options into the question with letter markers in one of
four styles ("A) x", "A: x", "A. x", each optionally comma-separated) and answer with the letter.
CMMD writes the options in prose and answers with the class name.

An option is (name, answer): `name` is what the decision model sees, `answer` is the string the
FLARE scorer expects when that option is predicted (the letter, or the CMMD class name).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SEPS = ").:"

# CMMD option sets: display name as the questions write it -> answer string exactly as the decks
# write it (the strings arm A was trained to generate, so A' scores those tokens). The scorer
# lowercases both sides.
CMMD_SETS = {
    "subtype": {"Luminal A": "Luminal a", "Luminal B": "Luminal b", "HER2-enriched": "Her2-enriched",
                "Triple negative": "Triple negative"},
    "diagnosis": {"Benign": "Benign", "Malignant": "Malignant"},
    "abnormality": {"Mass": "Mass", "Calcification": "Calcification", "Both": "Both"},
}


@dataclass
class Parsed:
    stem: str
    names: list[str]      # shown to the model, in the question's order
    answers: list[str]    # scorer string per option
    gold: int             # index of the gold option

    @property
    def k(self) -> int:
        return len(self.names)


def _marker(letter: str, sep: str) -> re.Pattern:
    # a letter marker starts the text or follows whitespace / a comma / a semicolon, and is
    # followed by its separator and whitespace
    return re.compile(rf"(?:(?<=^)|(?<=[\s,;])){letter}{re.escape(sep)}\s")


def parse_letter_options(question: str) -> tuple[str, list[str], list[str]] | None:
    """(stem, letters, option texts) for letter-marked questions, else None. Tries each separator
    style and keeps the one that yields the longest run A, B, C, ... (at least 2)."""
    best = None
    for sep in SEPS:
        m = _marker("A", sep).search(question)
        if not m:
            continue
        starts, ends = [m.start()], [m.end()]
        for letter in LETTERS[1:]:
            nxt = _marker(letter, sep).search(question, ends[-1])
            if not nxt:
                break
            starts.append(nxt.start())
            ends.append(nxt.end())
        if len(starts) < 2:
            continue
        texts = []
        for i in range(len(starts)):
            stop = starts[i + 1] if i + 1 < len(starts) else len(question)
            texts.append(question[ends[i]:stop].strip().rstrip(",;").strip())
        if any(not t for t in texts):
            continue
        if best is None or len(texts) > len(best[2]):
            stem = question[:starts[0]].strip()
            stem = re.sub(r"\s*Options:\s*$", "", stem).strip()
            stem = re.sub(r"^Question:\s*", "", stem).strip()
            best = (stem, list(LETTERS[:len(texts)]), texts)
    return best


def cmmd_set(question: str) -> str:
    q = question.lower()
    if "luminal" in q or "subtype" in q:
        return "subtype"
    if "malignant" in q or "benign" in q:
        return "diagnosis"
    if "calcification" in q or "mass" in q:
        return "abnormality"
    raise ValueError(f"CMMD question with no known option set: {question!r}")


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, n in enumerate(names):
        key = n.lower()
        out.append(n if key not in seen else f"{n} ({LETTERS[i]})")
        seen[key] = i
    return out


def parse(question: str, dataset: str, answer: str) -> Parsed:
    """Parse one FLARE cls question. Raises if the gold answer is not one of the options."""
    ans = str(answer).strip()
    if dataset == "CMMD":
        opts = CMMD_SETS[cmmd_set(question)]
        ql = question.lower()
        names = sorted(opts, key=lambda n: ql.find(n.lower()) if n.lower() in ql else 10_000)
        answers = [opts[n] for n in names]
        gold = [a.lower() for a in answers].index(ans.lower())  # ValueError if absent
        return Parsed(stem=question.strip(), names=names, answers=answers, gold=gold)
    got = parse_letter_options(question)
    if got is None:
        raise ValueError(f"{dataset}: no letter options in {question!r}")
    stem, letters, texts = got
    if ans.upper() not in letters:
        raise ValueError(f"{dataset}: gold {ans!r} not among parsed letters {letters} of {question!r}")
    return Parsed(stem=stem or question.strip(), names=_unique(texts), answers=letters,
                  gold=letters.index(ans.upper()))


def state_text(n_images: int) -> str:
    """The state: one `Image-i:` marker per image, as the baseline's bare prompt writes them, with the
    media placeholders train.mm expands into vision blocks."""
    return "\n".join(f"Image-{i + 1}: <image:{i + 1}>" for i in range(n_images))


def to_sft_row(rec: dict, media: list[dict], split: str) -> dict:
    """Source deck row (or validation-public record mapped to the same keys) -> train.sft row."""
    p = parse(rec["question"], rec["dataset"], rec["answer"])
    return {
        "id": rec["id"],
        "source": rec["dataset"],
        "task": "classification",
        "split": split,
        "state": state_text(len(media)),
        "question": {"type": "choice", "instructions": p.stem, "criteria": {n: None for n in p.names}},
        "target": {p.names[p.gold]: 1.0},
        "media": media,
        "meta": {"dataset": rec["dataset"], "answers": dict(zip(p.names, p.answers)),
                 "gold_answer": str(rec["answer"]), "image_group": rec.get("image_group"),
                 "question": rec["question"]},
    }
