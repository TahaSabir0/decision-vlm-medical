"""Unit tests for decision_vlm.multilabel on the two question styles (chestdr, periapical).
The full round-trip over every deck row runs in build_decks_ml.py on the training machine. If a FLARE holdout predictions file
exists locally, every multi-label case in it is also round-tripped here (703 cases)."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from decision_vlm.multilabel import NO, YES, answer_string, decide, parse, to_binary_rows  # noqa: E402

CHEST = ("What radiological findings are present in this chest X-ray? Select all that apply from the following: "
         "Pleural Effusion, Nodule, Pneumonia, Cardiomegaly, Hilar Enlargement, Old Fracture, Fibrosis, Aortic "
         "Calcification, Tortuous Aorta, Thickened Pleura, Tuberculosis, Pneumothorax, Emphysema, Atelectasis, "
         "Calcification, Pulmonary Edema, Increased Lung Markings, Elevated Diaphragm, Consolidation, Normal")
PERI = ("What conditions are evident on tooth 46 in this periapical radiograph? Select all that apply from the "
        "following, separate multiple selections with a semicolon: Dental Caries; Periradicular Lesions; Pulp "
        "Diseases; Chronic Injury of Tooth Hard Tissues; Disturbances of Eruption of Teeth; Periodontal Diseases; "
        "Endodontic Treatment, Restorative Treatment, and Complications.")
# Optional: a FLARE-format predictions file covering the holdout (set HOLDOUT_PREDS to enable the round-trip test)
HOLDOUT_PREDS = os.environ.get("HOLDOUT_PREDS", "")


def scorer_set(s):
    return {x.strip().lower() for x in re.split(r"[;,]", s) if x.strip()}


def test_chestdr():
    p = parse(CHEST, "Aortic Calcification, Tortuous Aorta")
    assert p.stem == "What radiological findings are present in this chest X-ray?"
    assert len(p.labels) == 20 and p.sep == ", " and p.labels[-1] == "Normal"
    assert [p.labels[i] for i in p.gold] == ["Aortic Calcification", "Tortuous Aorta"]
    # "Calcification" is its own label, distinct from "Aortic Calcification"
    assert [p.labels[i] for i in parse(CHEST, "Calcification").gold] == ["Calcification"]


def test_chestdr_empty_stem():
    q = CHEST[CHEST.index("Select"):]
    p = parse(" " + q, "Normal")
    assert p.stem == "" and p.labels[p.gold[0]] == "Normal"


def test_periapical_compound_label():
    p = parse(PERI, "Periradicular Lesions; Endodontic Treatment, Restorative Treatment, and Complications")
    assert len(p.labels) == 7 and p.sep == "; "
    assert p.labels[-1] == "Endodontic Treatment, Restorative Treatment, and Complications"
    assert p.gold == [1, 6]
    s = answer_string(p.labels, p.gold, p.sep)
    assert s == "Periradicular Lesions; Endodontic Treatment, Restorative Treatment, and Complications"


def test_bad_gold_raises():
    for ans in ("Fracture", ""):
        try:
            parse(CHEST, ans)
        except ValueError:
            continue
        raise AssertionError(f"no error for {ans!r}")


def test_decide():
    assert decide([0.1, 0.6, 0.5, 0.2], 0.5) == [1, 2]
    assert decide([0.1, 0.3, 0.2], 0.5) == [1]  # fallback: the argmax label


def test_binary_rows():
    rec = {"id": "x1", "question": PERI, "answer": "Dental Caries", "dataset": "periapical", "images": ["a.png"]}
    rows = to_binary_rows(rec, [{"type": "image", "path": "a.png", "h": 1, "w": 1}], "train", "Image-1: <image:1>")
    assert len(rows) == 7 and rows[0]["id"] == "x1#L00"
    assert [next(iter(r["target"])) for r in rows] == [YES] + [NO] * 6
    assert all(r["question"] == {"type": "noul", "instructions": f"Does this finding apply: {r['meta']['label']}?"}
               for r in rows)
    assert rows[3]["meta"]["label"] == "Chronic Injury of Tooth Hard Tissues"
    assert rows[0]["state"] == "Image-1: <image:1>\n\n" + PERI and rows[0]["meta"]["context"] == PERI
    assert len({r["state"] for r in rows}) == 1  # one shared state per case


def test_holdout_roundtrip():
    if not HOLDOUT_PREDS or not os.path.exists(HOLDOUT_PREDS):
        return
    recs = [r for r in json.load(open(HOLDOUT_PREDS, encoding="utf-8")) if r["TaskType"] == "multi-label classification"]
    assert len(recs) == 703
    for r in recs:
        p = parse(r["Question"], r["gt_answer"])
        assert scorer_set(answer_string(p.labels, p.gold, p.sep)) == scorer_set(r["gt_answer"]), r["sample_key"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
