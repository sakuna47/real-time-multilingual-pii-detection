"""Is a newly trained XLM-R better than the one in use? Compared inside the whole detector, on validate prompts only.

    python -m src.detect.compare_models xlmr_b3 xlmr_b4      # -> data/results/compare_xlmr_b3_xlmr_b4.json

Reads the saved answers of both models (data/results/ner/predictions). The rule was fixed on 2026-12-31, before `xlmr_b4` was
trained: English may only improve if the Sri Lankan prompts do not pay for it. The test set is not used here.
"""

from __future__ import annotations

import argparse
import json
import sys

from ..common.paths import data_root
from ..pii_data.record import iter_jsonl
from .ablation import model_answers
from .evaluate_merge import FILES, answers, gold_all
from .merge import MERGE_VERSION

SRI_LANKAN, ENGLISH = ("validate", "validate_mixed"), ("english_lk_validate", "english_validate")
MOST_F1_LOST = 0.003           # on each of the Sri Lankan sets
MOST_FLAGGED_MORE = 0.01       # share of clean prompts wrongly flagged, on each of the Sri Lankan sets
LEAST_ENGLISH_GAIN = 0.02      # on at least one English set, and neither may get worse


def measure(records: list[dict], found: list[list[dict]]) -> dict:
    """Exact start, end and type."""
    tp = fp = fn = clean = flagged = 0
    for r, spans in zip(records, found):
        gold, pred = set(gold_all(r)), {(s["start"], s["end"], s["label"]) for s in spans}
        tp, fp, fn = tp + len(gold & pred), fp + len(pred - gold), fn + len(gold - pred)
        if not gold:
            clean, flagged = clean + 1, flagged + bool(pred)
    return {"f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0, "precision": round(tp / (tp + fp), 4) if tp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp else 0.0, "clean_flagged": flagged, "clean": clean, "prompts": len(records)}


def decide(old: dict[str, dict], new: dict[str, dict]) -> tuple[bool, list[str]]:
    """(use the new model?, reasons against it)"""
    share = lambda m: m["clean_flagged"] / max(1, m["clean"])
    against = []
    for s in SRI_LANKAN:
        if round(old[s]["f1"] - new[s]["f1"], 4) > MOST_F1_LOST:
            against.append(f"{s}: F1 fell from {old[s]['f1']} to {new[s]['f1']}")
        if round(share(new[s]) - share(old[s]), 6) > MOST_FLAGGED_MORE:
            against.append(f"{s}: clean prompts flagged rose from {old[s]['clean_flagged']} to {new[s]['clean_flagged']} of {old[s]['clean']}")
    gains = {s: round(new[s]["f1"] - old[s]["f1"], 4) for s in ENGLISH}
    against += [f"{s}: F1 fell by {-g}" for s, g in gains.items() if g < 0]
    if max(gains.values()) < LEAST_ENGLISH_GAIN:
        against.append(f"English gained less than {LEAST_ENGLISH_GAIN}: {gains}")
    return not against, against


def scores(model: str, splits=(*SRI_LANKAN, *ENGLISH)) -> dict[str, dict]:
    out = {}
    for split in splits:
        records = list(iter_jsonl(data_root() / "splits" / FILES[split]))
        saved = model_answers(model, split)
        if not saved or any(r["id"] not in saved for r in records):
            raise SystemExit(f"{model} has no answers for all prompts of {split} (data/results/ner/predictions)")
        both = answers(records, saved)
        out[split] = {**measure(records, both["merged"]), "xlmr_alone_f1": measure(records, both["xlmr"])["f1"]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new", nargs="?", help="leave out to see only the scores of `old`")
    args = ap.parse_args(argv)
    result = {"merge_version": MERGE_VERSION, args.old: scores(args.old)}
    if args.new:
        result[args.new] = scores(args.new)
        result["use_new"], result["against"] = decide(result[args.old], result[args.new])
        path = data_root() / "results" / f"compare_{args.old}_{args.new}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
