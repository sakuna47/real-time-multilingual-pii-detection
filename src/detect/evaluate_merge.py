"""Score the regex layer, XLM-R and the merger on the same prompts, over all 14 types.

    python -m src.detect.evaluate_merge validate validate_mixed --model xlmr_b3 --out data/results/merge_xlmr_b3.json

Reads XLM-R's saved answers (data/results/ner/predictions/<model>_<split>.jsonl), so it needs no model and takes seconds.
Same rule as the other scores: start, end and type must all be exact. The test split is refused until it is frozen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..common.paths import data_root
from ..ner.errors import analyse, load_predictions
from ..ner.predict import score
from ..pii_data.record import XLMR_LABELS, iter_jsonl
from ..validate.refresh_test import require_frozen
from .merge import LIMITS, MERGE_VERSION, Limits, merge, type_of
from .regex_engine import ENGINE_VERSION, Detection, detect

ALONE = 0.9          # score limit of XLM-R without the merger, as reported by src/ner/report.py
ALL_TYPES = (*XLMR_LABELS, "CREDIT_CARD", "VEHICLE_NUMBER")
FILES = {"validate": "sri_lankan/dev.jsonl", "validate_mixed": "sri_lankan_mixed/validate_mixed.jsonl",
         "test": "sri_lankan/test.jsonl", "test_mixed": "sri_lankan_mixed/test_mixed.jsonl", "english_validate": "english_pii/validate.jsonl",
         "english_lk_validate": "english_lk/validate.jsonl", "test_english": "english_lk/test.jsonl"}


def gold_all(rec: dict) -> list[tuple[int, int, str]]:
    """(start, end, type) for all 14 types."""
    return [(s["start"], s["end"], "NIC" if s["label"] == "ID_NUMBER" and (s.get("subtype") or "").startswith("NIC_") else s["label"])
            for s in rec["spans"]]


def as_spans(found: list[Detection]) -> list[dict]:
    return [{"start": d.start, "end": d.end, "label": type_of(d), "score": d.score} for d in found]


def answers(records: list[dict], saved: dict[str, list[dict]], limits: Limits = LIMITS) -> dict[str, list[list[dict]]]:
    """The three systems' answers for the same records."""
    out: dict[str, list] = {"regex": [], "xlmr": [], "merged": []}
    for r in records:
        found = detect(r["text"], 0)
        out["regex"].append(as_spans(merge(r["text"], found, None)))
        out["xlmr"].append([s for s in saved[r["id"]] if s["score"] >= ALONE])
        out["merged"].append(as_spans(merge(r["text"], found, saved[r["id"]], limits)))
    return out


def report(records: list[dict], spans: list[list[dict]]) -> dict:
    full = score(records, spans, gold_all, ALL_TYPES)
    more, _ = analyse(records, {r["id"]: s for r, s in zip(records, spans)}, gold_of=gold_all)
    return {**full, "values_missed_completely": more["values_missed_completely"], "prompts": more["prompts"],
            "prompts_fully_right": more["prompts_fully_right"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splits", nargs="+", choices=FILES)
    ap.add_argument("--model", default="xlmr_b3")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    result = {"model": args.model, "engine_version": ENGINE_VERSION, "merge_version": MERGE_VERSION, "limits": vars(LIMITS)}
    for split in args.splits:
        require_frozen(split)
        records = list(iter_jsonl(data_root() / "splits" / FILES[split]))
        saved = load_predictions(data_root() / "results" / "ner" / "predictions" / f"{args.model}_{split}.jsonl")
        result[split] = {k: report(records, v) for k, v in answers(records, saved).items()}
        print(f"\n{split}: {len(records)} prompts\n{'':8}{'P':>7}{'R':>7}{'F1':>7}{'macro':>7}{'look-alikes':>13}{'missed':>8}{'clean flagged':>15}")
        for k, r in result[split].items():
            looks = r["hard_negatives"] if r["hard_negatives"]["records"] else r["mixed"]
            hit, n = (looks.get("with_detection", looks.get("flagged")), looks.get("records", looks.get("lookalikes")))
            m, p = r["micro"], r["prompts"]
            print(f"{k:8}{m['precision']:7.3f}{m['recall']:7.3f}{m['f1']:7.3f}{r['macro_f1']:7.3f}{f'{hit}/{n}':>13}"
                  f"{r['values_missed_completely']['n']:8}{str(p['fp']) + '/' + str(p['fp'] + p['tn']):>15}")
        print(f"{'':16}" + "".join(f"{k:>9}" for k in result[split]))
        for t in ALL_TYPES:
            print(f"{t:16}" + "".join(f"{r['by_type'].get(t, {}).get('f1', 0):9.3f}" for r in result[split].values()))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
