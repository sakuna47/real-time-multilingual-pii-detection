"""Split report: per-type span counts by split, and how many test values also occur in training.

    python -m src.pii_data.leakage data/splits/sri_lankan
    python -m src.pii_data.leakage data/splits/sri_lankan --gate     # exit 1 unless every target is met

Prints JSON and writes <folder>/leakage_report.json. "seen_in_train" is the share of test spans whose
exact value also appears as a span value of the same label in the train split.

--gate checks the dataset targets set on 2026-11-27 (issues 17-20), see GATES:
  #17 no generated test value of any type also in train (names found in real prompts, source_labels found_name, are
  reported in found_names_seen_in_train instead: Gandhi or Stephanie may occur anywhere); #18 real chat prompts (WildChat, Aya) are at least 40%
  of test PII records; #19 at least 100 test spans of every type; #20 no test hard negative uses a train
  template and at least 100 test hard negatives per variety.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .record import training_label

GATES = {"max_seen_share": 0.0, "min_real_prompt_share": 0.40, "min_test_spans": 100,
         "max_template_overlap": 0, "min_test_negatives_per_variety": 100}
REAL_PROMPT_PREFIXES = ("wildchat", "aya")
VARIETIES = ("si", "ta", "si-en", "ta-en", "si-rom", "ta-rom")


def is_found(span: dict) -> bool:
    """A name that was missing a label at first (src/validate/names_apply.py); it stands in the real source text."""
    return "found_name" in (span.get("source_labels") or [])


def report(folder: Path) -> dict:
    splits = {s: [json.loads(l) for l in open(folder / f"{s}.jsonl", encoding="utf-8") if l.strip()]
              for s in ("train", "dev", "test")}
    counts: dict[str, Counter] = {s: Counter() for s in splits}
    train_values: dict[str, set] = defaultdict(set)
    found_train: set = set()
    for s, recs in splits.items():
        for r in recs:
            for sp in r["spans"]:
                lab = training_label(sp, "xlmr") or sp["label"]
                counts[s][lab] += 1
                if s == "train":
                    (found_train if is_found(sp) else train_values[lab]).add(sp["value"])
    seen = {}
    for lab in sorted(counts["test"]):
        vals = [sp["value"] for r in splits["test"] for sp in r["spans"]
                if (training_label(sp, "xlmr") or sp["label"]) == lab and not is_found(sp)]
        hit = sum(v in train_values[lab] for v in vals)
        seen[lab] = {"test_spans": len(vals), "seen_in_train": hit, "share": round(hit / len(vals), 3) if vals else 0}
    names = [(sp["value"], is_found(sp)) for r in splits["test"] for sp in r["spans"] if sp["label"] == "PERSON"]
    every_train = found_train | train_values["PERSON"]
    either = [v for v, found in names if v in every_train and (found or v in found_train)]
    found_seen = {"test_names": len(names), "seen_in_train": len(either), "share": round(len(either) / len(names), 3) if names else 0}
    neg = {s: sum("hard_negative" in r.get("tags", []) for r in recs) for s, recs in splits.items()}
    neg_var = {s: dict(Counter(r["ext"]["variety"] for r in recs if "hard_negative" in r.get("tags", [])))
               for s, recs in splits.items()}
    tpl = {s: Counter(r["origin"].get("template_id") for r in recs if "hard_negative" in r.get("tags", []))
           for s, recs in splits.items()}
    shared = set(tpl["test"]) & set(tpl["train"])
    templates = {"distinct_train": len(tpl["train"]), "distinct_test": len(tpl["test"]),
                 "test_templates_also_in_train": len(shared),
                 "test_negatives_using_a_train_template": sum(tpl["test"][t] for t in shared)}
    pii_src = {s: dict(Counter(r["id"].split(":", 1)[0].removesuffix("-tr") for r in recs if r["spans"]))
               for s, recs in splits.items()}
    test_pii = sum(pii_src["test"].values())
    real = sum(n for k, n in pii_src["test"].items() if k in REAL_PROMPT_PREFIXES)
    out = {"records": {s: len(v) for s, v in splits.items()}, "hard_negatives": neg,
           "pii_records_by_source": pii_src,
           "test_real_prompt_share": round(real / test_pii, 3) if test_pii else 0,
           "negative_templates": templates,
           "hard_negatives_by_variety": neg_var,
           "spans_by_label": {lab: {s: counts[s][lab] for s in splits} for lab in sorted(set().union(*counts.values()))},
           "test_values_seen_in_train": seen, "found_names_seen_in_train": found_seen}
    (folder / "leakage_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def gate(rep_: dict, g: dict = GATES) -> list[str]:
    """Targets not met (empty list = all met)."""
    fails = []
    for lab, s in rep_["test_values_seen_in_train"].items():
        if s["share"] > g["max_seen_share"]:
            fails.append(f"#17 {lab}: {s['seen_in_train']} of {s['test_spans']} test values also in train")
    if rep_["test_real_prompt_share"] < g["min_real_prompt_share"]:
        fails.append(f"#18 real prompts are {rep_['test_real_prompt_share']:.0%} of test PII records "
                     f"(target {g['min_real_prompt_share']:.0%})")
    for lab, by in rep_["spans_by_label"].items():
        if by["test"] < g["min_test_spans"]:
            fails.append(f"#19 {lab}: {by['test']} test spans (target {g['min_test_spans']})")
    t = rep_["negative_templates"]["test_negatives_using_a_train_template"]
    if t > g["max_template_overlap"]:
        fails.append(f"#20 {t} test hard negatives use a train template")
    by_var = rep_["hard_negatives_by_variety"]["test"]
    for v in VARIETIES:
        if by_var.get(v, 0) < g["min_test_negatives_per_variety"]:
            fails.append(f"#20 {v}: {by_var.get(v, 0)} test hard negatives "
                         f"(target {g['min_test_negatives_per_variety']})")
    return fails


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--gate", action="store_true", help="exit 1 unless every dataset target (GATES) is met")
    args = ap.parse_args(argv)
    r = report(args.folder)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    if args.gate:
        fails = gate(r)
        print("\nGATES:", "all targets met" if not fails else f"{len(fails)} not met")
        for f in fails:
            print("  NOT MET", f)
        return 1 if fails else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
