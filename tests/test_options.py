"""Unit tests on the question styles seen in the decks.
The full round-trip over every train / holdout / validation-public row runs in build_decks.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from decision_vlm.options import parse, state_text  # noqa: E402

CASES = [
    ("BUS-UCLM", "Question: What conclusion is supported by the breast ultrasound imaging? Options: A) Benign lesion "
                 "B) Malignant lesion C) No lesion", "C",
     "What conclusion is supported by the breast ultrasound imaging?", ["Benign lesion", "Malignant lesion", "No lesion"]),
    ("bone_marrow", "Question: Which of these conditions matches the bone marrow morphology? Options: A: Normal bone "
                    "marrow B: Myelofibrosis C: Myelodysplastic syndrome", "B",
     "Which of these conditions matches the bone marrow morphology?",
     ["Normal bone marrow", "Myelofibrosis", "Myelodysplastic syndrome"]),
    ("bcn20000", "What disease can you find from the image? A. Actinic Keratosis B. Basal Cell Carcinoma C. Nevus", "C",
     "What disease can you find from the image?", ["Actinic Keratosis", "Basal Cell Carcinoma", "Nevus"]),
    ("neojaundice", "Does this newborn require phototherapy treatment for jaundice? A. No Treatment, B. Treatment "
                    "Required", "A",
     "Does this newborn require phototherapy treatment for jaundice?", ["No Treatment", "Treatment Required"]),
    ("fundus", "Examine this fundus image and identify the primary diagnosis. A: Normal, B: Diabetic Retinopathy, "
               "C: Age-related Macular Degeneration, D: Glaucoma, E: Other", "E",
     "Examine this fundus image and identify the primary diagnosis.",
     ["Normal", "Diabetic Retinopathy", "Age-related Macular Degeneration", "Glaucoma", "Other"]),
    ("retino", "What is the diabetic retinopathy grade in this image? A. No DR (No Diabetic Retinopathy) B. Mild NPDR "
               "(Non-Proliferative Diabetic Retinopathy) C. Moderate NPDR D. Severe NPDR E. PDR (Proliferative "
               "Diabetic Retinopathy)", "D",
     "What is the diabetic retinopathy grade in this image?",
     ["No DR (No Diabetic Retinopathy)", "Mild NPDR (Non-Proliferative Diabetic Retinopathy)", "Moderate NPDR",
      "Severe NPDR", "PDR (Proliferative Diabetic Retinopathy)"]),
]


def test_letter_styles():
    for ds, q, ans, stem, names in CASES:
        p = parse(q, ds, ans)
        assert p.stem == stem, (ds, p.stem)
        assert p.names == names, (ds, p.names)
        assert p.answers[p.gold] == ans
        assert p.answers == list("ABCDEFGHIJK"[:len(names)])


def test_cmmd():
    p = parse("According to image features, is this tumor Luminal A, Luminal B, HER2-enriched, or Triple negative?",
              "CMMD", "Her2-enriched")
    assert p.names == ["Luminal A", "Luminal B", "HER2-enriched", "Triple negative"]
    assert p.answers[p.gold] == "Her2-enriched"
    assert p.answers == ["Luminal a", "Luminal b", "Her2-enriched", "Triple negative"]
    p = parse("Is this mammogram image best classified as Benign or Malignant?", "CMMD", "Malignant")
    assert p.names == ["Benign", "Malignant"] and p.gold == 1
    p = parse("Which abnormality type is visible: Calcification, Mass, or Both?", "CMMD", "Mass")
    assert p.names == ["Calcification", "Mass", "Both"] and p.answers[p.gold] == "Mass"


def test_bad_gold_raises():
    try:
        parse("Pick one. A. x B. y", "iugc", "C")
    except ValueError:
        return
    raise AssertionError("gold outside the options must raise")


def test_state():
    assert state_text(2) == "Image-1: <image:1>\nImage-2: <image:2>"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
