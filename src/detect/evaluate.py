"""Score the L1 regex engine on a split file (exact span + type match).

    python -m src.detect.evaluate data/splits/sri_lankan/train.jsonl --errors 5     # tune on train only
    python -m src.detect.evaluate data/splits/sri_lankan/test.jsonl --out data/results/l1_regex_test.json

Types: NIC, PHONE, EMAIL, IP_ADDRESS, CREDIT_CARD, CVV, PLATE, CHASSIS. A detection is correct only if
start, end and type all equal a gold span. `overlap_recall` also counts a gold span covered by a detection
of its type with other edges. False-positive rate = share of hard-negative records with any detection.

`modes` shows other operating points: `pii_records_only` leaves the hard negatives out; `confirmed_only` drops
NIC/PHONE detections scored below 0.9; `all_candidates` also keeps the doubtful ones (score below 0.5), which is
what the span merger receives.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .regex_engine import ENGINE_VERSION, detect

CONFIRMED = 0.9               # at or above: distinctive format or a supporting word

TYPES = ("NIC", "PHONE", "EMAIL", "IP_ADDRESS", "CREDIT_CARD", "PLATE", "CVV", "CHASSIS")


def type_of(label: str, subtype: str | None) -> str | None:
    """Evaluation type of a span; None = not a regex-engine type."""
    if label == "ID_NUMBER":
        return "NIC" if (subtype or "").startswith("NIC_") else None
    if label == "CREDIT_CARD":
        return "CVV" if subtype == "CVV" else "CREDIT_CARD"
    if label == "VEHICLE_NUMBER":
        return subtype if subtype in ("PLATE", "CHASSIS") else None
    return label if label in TYPES else None


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def evaluate(records: list[dict]) -> tuple[dict, dict]:
    """(report, errors): errors maps "FN NIC" / "FP PHONE" to example contexts."""
    tp, fp, fn, part = Counter(), Counter(), Counter(), Counter()
    by_var: dict[str, Counter] = defaultdict(Counter)
    neg, neg_hit, kind, kind_hit = Counter(), Counter(), Counter(), Counter()
    errors: dict[str, list] = defaultdict(list)
    pii_only = Counter()
    confirmed, confirmed_neg, everything, every_neg = Counter(), 0, Counter(), 0
    ms = []
    for r in records:
        text, var = r["text"], (r.get("ext") or {}).get("variety") or r["language"]["primary"]
        t0 = time.perf_counter()
        dets = detect(text)
        ms.append((time.perf_counter() - t0) * 1000)
        gold = {(s["start"], s["end"], k) for s in r["spans"] if (k := type_of(s["label"], s.get("subtype")))}
        pred = {(d.start, d.end, type_of(d.label, d.subtype)) for d in dets}
        sure = {(d.start, d.end, k) for d in dets
                if (k := type_of(d.label, d.subtype)) not in ("NIC", "PHONE") or d.score >= CONFIRMED}
        confirmed.update(tp=len(sure & gold), fp=len(sure - gold), fn=len(gold - sure))
        cand = {(d.start, d.end, type_of(d.label, d.subtype)) for d in detect(text, 0)}
        everything.update(tp=len(cand & gold), fp=len(cand - gold), fn=len(gold - cand))
        if "hard_negative" in r.get("tags", []):
            confirmed_neg += bool(sure)
            every_neg += bool(cand)
            k = r["ext"].get("distractor_kind", "?")
            neg[var] += 1
            kind[k] += 1
            neg_hit[var] += bool(pred)
            kind_hit[k] += bool(pred)
        else:
            pii_only.update(tp=len(pred & gold), fp=len(pred - gold), fn=len(gold - pred))
        for s, e, k in pred & gold:
            tp[k] += 1
            by_var[var]["tp"] += 1
        for name, items, count in (("FN", gold - pred, fn), ("FP", pred - gold, fp)):
            for s, e, k in items:
                count[k] += 1
                by_var[var][name.lower()] += 1
                if name == "FN" and any(k == k2 and s < e2 and s2 < e for s2, e2, k2 in pred):
                    part[k] += 1
                errors[f"{name} {k}"].append(
                    (r["id"], text[max(0, s - 45):s].replace("\n", "|") + "[[" + text[s:e] + "]]"
                     + text[e:e + 25].replace("\n", "|")))
    ms.sort()
    n_neg = sum(neg.values())
    report = {
        "engine_version": ENGINE_VERSION, "records": len(records),
        "by_type": {k: {**prf(tp[k], fp[k], fn[k]),
                        "overlap_recall": round((tp[k] + part[k]) / (tp[k] + fn[k]), 4) if tp[k] + fn[k] else 0.0}
                    for k in TYPES if tp[k] + fp[k] + fn[k]},
        "micro": prf(sum(tp.values()), sum(fp.values()), sum(fn.values())),
        "modes": {"pii_records_only": prf(pii_only["tp"], pii_only["fp"], pii_only["fn"]),
                  "confirmed_only": {**prf(confirmed["tp"], confirmed["fp"], confirmed["fn"]),
                                     "hard_negatives_with_detection": confirmed_neg},
                  "all_candidates": {**prf(everything["tp"], everything["fp"], everything["fn"]),
                                     "hard_negatives_with_detection": every_neg}},
        "by_variety": {v: prf(c["tp"], c["fp"], c["fn"]) for v, c in sorted(by_var.items())},
        "hard_negatives": {"records": n_neg, "with_detection": sum(neg_hit.values()),
                           "false_positive_rate": round(sum(neg_hit.values()) / n_neg, 4) if n_neg else None,
                           "by_kind": {k: f"{kind_hit[k]}/{n}" for k, n in sorted(kind.items())},
                           "by_variety": {k: f"{neg_hit[k]}/{n}" for k, n in sorted(neg.items())}},
        "latency_ms": {"median": round(ms[len(ms) // 2], 3), "p95": round(ms[int(len(ms) * .95)], 3),
                       "max": round(ms[-1], 3)} if ms else {},
    }
    return report, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--errors", type=int, default=0, help="print N examples per kind of error (use on train only)")
    ap.add_argument("--out", type=Path, help="also write the report as JSON")
    args = ap.parse_args(argv)
    records = [json.loads(line) for line in open(args.file, encoding="utf-8") if line.strip()]
    report, errors = evaluate(records)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    for k, items in sorted(errors.items()) if args.errors else []:
        print(f"\n{k} ({len(items)})")
        step = max(1, len(items) // args.errors)
        for rid, ctx in items[::step][:args.errors]:
            print("   ", rid, ctx)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"file": args.file.as_posix(), **report}, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
