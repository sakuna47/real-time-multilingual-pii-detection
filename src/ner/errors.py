"""What does a detector get wrong? Works on saved predictions, so it needs no model and takes seconds.

    python -m src.ner.errors data/splits/sri_lankan/dev.jsonl data/results/ner/predictions/xlmr_b2_validate.jsonl

Predictions file: one {"id", "spans": [{start, end, label, score}]} per record. Three views of the same answers:

- values  exact start, end and type (the F1 used everywhere else), and how each mistake happened
- words   every word is personal data or not: accuracy and false-flag rate. Accuracy looks high because most
          words are not personal data, so never report it alone
- prompts does the prompt hold personal data at all? This decides whether the user sees a warning

Never run this on the test split before it is frozen.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..detect.evaluate import prf
from ..pii_data.record import iter_jsonl
from .data import gold_spans


def binary(tp: int, fp: int, fn: int, tn: int) -> dict:
    n = tp + fp + fn + tn
    return {**prf(tp, fp, fn), "tn": tn, "accuracy": round((tp + tn) / n, 4) if n else None,
            "false_flag_rate": round(fp / (fp + tn), 4) if fp + tn else None}


def overlaps(a: tuple, b: tuple) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def analyse(records: list[dict], predictions: dict[str, list[dict]], min_score: float = 0.0,
            gold_of=gold_spans) -> tuple[dict, list]:
    """(report, mistakes). A mistake is (reason, type, record, start, end, score)."""
    value, word, prompt, perfect = Counter(), Counter(), Counter(), 0
    reasons, missed, mistakes = Counter(), Counter(), []
    for r in records:
        gold = gold_of(r)
        other = [(s["start"], s["end"], s["label"]) for s in r["spans"]]            # also the regex-only types
        found = [(p["start"], p["end"], p["label"], p["score"]) for p in predictions[r["id"]] if p["score"] >= min_score]
        pred = {p[:3] for p in found}
        value.update(tp=len(pred & set(gold)), fp=len(pred - set(gold)), fn=len(set(gold) - pred))
        perfect += pred == set(gold)
        prompt["tp" if gold and pred else "fn" if gold else "fp" if pred else "tn"] += 1
        for m in re.finditer(r"\S+", r["text"]):
            g, p = any(overlaps(m.span(), s) for s in gold), any(overlaps(m.span(), s) for s in pred)
            word["tp" if g and p else "fn" if g else "fp" if p else "tn"] += 1
        for s, e, k, score in found:
            if (s, e, k) in gold:
                continue
            near = [g for g in gold if overlaps((s, e), g)]
            why = ("wrong edges" if any(g[2] == k for g in near) else "wrong type" if near else
                   "regex-only type" if any(overlaps((s, e), o) for o in other) else
                   "look-alike" if any(overlaps((s, e), (d["start"], d["end"])) for d in r.get("distractors") or []) else
                   "not labelled")
            reasons[f"{why}: {k}"] += 1
            mistakes.append((why, k, r, s, e, score))
        for s, e, k in set(gold) - pred:
            if not any(overlaps((s, e), p) for p in pred):
                missed[k] += 1
                mistakes.append(("missed", k, r, s, e, None))
    by_reason = Counter()
    for k, n in reasons.items():
        by_reason[k.split(":")[0]] += n
    c = lambda x: (x["tp"], x["fp"], x["fn"], x["tn"])  # noqa: E731
    total = value["tp"] + value["fn"]
    return {"records": len(records), "values": prf(*c(value)[:3]), "words": binary(*c(word)), "prompts": binary(*c(prompt)),
            "prompts_fully_right": round(perfect / len(records), 4),
            "values_missed_completely": {"n": sum(missed.values()), "share": round(sum(missed.values()) / total, 4) if total else None,
                                         "by_type": dict(missed.most_common())},
            "false_positives": {"by_reason": dict(by_reason.most_common()), "detail": dict(reasons.most_common(25))}}, mistakes


def load_predictions(path: str | Path) -> dict[str, list[dict]]:
    with open(path, encoding="utf-8") as f:
        return {x["id"]: x["spans"] for x in map(json.loads, f)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", type=Path)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    report, _ = analyse(list(iter_jsonl(args.records)), load_predictions(args.predictions), args.min_score)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
