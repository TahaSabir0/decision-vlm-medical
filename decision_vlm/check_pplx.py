"""CPU pre-launch check for the pplx-decider-flash-v1.3 probe (no GPU, no model weights loaded).

Tokenizes every row of the given decks with Perplexity's own Encoder (processor only) and checks: one readout
marker per sequence at the last position, option count <= 255, answer codes = single tokens matching
decision_config.json, max sequence length. Writes the first rendered prompt of each deck.

  python -m decision_vlm.check_pplx --model $PPLX --deck valpub=$DATA/valpub_cls.jsonl --deck devselect=... --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from decision_vlm.score_d1 import load_rows
from decision_vlm.score_pplx import PPLX_REVISION, request, runtime


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--deck", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default=None, help="train deck: also write its lengths cache for decision_vlm.train_pplx")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoProcessor

    if (Path(a.model) / "REVISION").read_text().strip() != PPLX_REVISION:
        raise SystemExit("snapshot revision mismatch")
    _, protocol = runtime(a.model)
    cfg = json.loads((Path(a.model) / "decision_config.json").read_text())
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    proc.image_processor.size = {"shortest_edge": protocol.MIN_PIXELS, "longest_edge": int(cfg["max_pixels"])}
    tok = proc.tokenizer
    bad_codes = [c for c, t in zip(cfg["codes"], cfg["token_ids"]) if tok.encode(c, add_special_tokens=False) != [t]]
    if bad_codes:
        raise SystemExit(f"answer codes differ from tokenizer: {bad_codes[:5]}")
    enc = protocol.Encoder(proc, cfg["codes"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"revision": PPLX_REVISION, "shipped_temperature": cfg["temperature"], "max_pixels": cfg["max_pixels"]}
    for spec in a.deck:
        name, _, path = spec.partition("=")
        rows = load_rows(path)
        lengths, kmax = [], 0
        for i, r in enumerate(rows):
            plan = enc.plan(request(r), None, "separate")
            if len(plan) != 1 or len(plan[0].keys) != 1:
                raise SystemExit(f"{r['id']}: expected one sequence with one question")
            e = plan[0]
            if int(e.markers[0]) != e.length - 1 or e.counts[0] != len(r["question"]["criteria"]):
                raise SystemExit(f"{r['id']}: marker/option count mismatch")
            lengths.append(e.length)
            kmax = max(kmax, e.counts[0])
            if i == 0:
                (out / f"first_prompt_{name}.txt").write_text(tok.decode(e.input_ids.tolist()), encoding="utf-8")
        lengths.sort()
        report[name] = {"rows": len(rows), "max_len": lengths[-1], "p50_len": lengths[len(lengths) // 2],
                        "max_options": kmax}
        print(name, report[name], flush=True)
    if a.train:  # training-row lengths, cached for decision_vlm.train_pplx (same key and encoding as there)
        rows = load_rows(a.train)
        lengths = []
        for r in rows:
            e = enc.plan(request(r), None, "separate")[0]
            if int(e.markers[0]) != e.length - 1 or e.counts[0] != len(r["question"]["criteria"]):
                raise SystemExit(f"{r['id']}: marker/option count mismatch")
            lengths.append(e.length)
        key = {"revision": PPLX_REVISION, "rows": len(rows), "ids": [rows[0]["id"], rows[-1]["id"]]}
        Path(a.train).with_suffix(".pplx_lengths.json").write_text(json.dumps({"key": key, "lengths": lengths}))
        s = sorted(lengths)
        report["train"] = {"rows": len(rows), "max_len": s[-1], "p50_len": s[len(s) // 2], "total_tokens": sum(s)}
        print("train", report["train"], flush=True)
    (out / "check_pplx.json").write_text(json.dumps(report, indent=1))
    print("CHECK_PPLX_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
