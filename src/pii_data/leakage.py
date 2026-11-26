"""Split report: per-type span counts by split, and how many test values also occur in training.

    python -m src.pii_data.leakage data/splits/sri_lankan

Prints JSON and writes <folder>/leakage_report.json. "seen_in_train" is the share of test spans whose
exact value also appears as a span value of the same label in the train split.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .record import training_label


def report(folder: Path) -> dict:
    splits = {s: [json.loads(l) for l in open(folder / f"{s}.jsonl", encoding="utf-8") if l.strip()]
              for s in ("train", "dev", "test")}
    counts: dict[str, Counter] = {s: Counter() for s in splits}
    train_values: dict[str, set] = defaultdict(set)
    for s, recs in splits.items():
        for r in recs:
            for sp in r["spans"]:
                lab = training_label(sp, "xlmr") or sp["label"]
                counts[s][lab] += 1
                if s == "train":
                    train_values[lab].add(sp["value"])
    seen = {}
    for lab in sorted(counts["test"]):
        vals = [sp["value"] for r in splits["test"] for sp in r["spans"]
                if (training_label(sp, "xlmr") or sp["label"]) == lab]
        hit = sum(v in train_values[lab] for v in vals)
        seen[lab] = {"test_spans": len(vals), "seen_in_train": hit, "share": round(hit / len(vals), 3) if vals else 0}
    neg = {s: sum("hard_negative" in r.get("tags", []) for r in recs) for s, recs in splits.items()}
    neg_var = {s: dict(Counter(r["ext"]["variety"] for r in recs if "hard_negative" in r.get("tags", [])))
               for s, recs in splits.items()}
    tpl = {s: Counter(r["origin"].get("template_id") for r in recs if "hard_negative" in r.get("tags", []))
           for s, recs in splits.items()}
    shared = set(tpl["test"]) & set(tpl["train"])
    templates = {"distinct_train": len(tpl["train"]), "distinct_test": len(tpl["test"]),
                 "test_templates_also_in_train": len(shared),
                 "test_negatives_using_a_train_template": sum(tpl["test"][t] for t in shared)}
    out = {"records": {s: len(v) for s, v in splits.items()}, "hard_negatives": neg,
           "negative_templates": templates,
           "hard_negatives_by_variety": neg_var,
           "spans_by_label": {lab: {s: counts[s][lab] for s in splits} for lab in sorted(set().union(*counts.values()))},
           "test_values_seen_in_train": seen}
    (folder / "leakage_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    print(json.dumps(report(ap.parse_args(argv).folder), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
