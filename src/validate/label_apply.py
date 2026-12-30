"""Read the answers of the label review pages: how good are the labels, and correct them.

    python -m src.validate.label_apply labels_sinhala_a1.json labels_tamil_a2.json            # report only
    python -m src.validate.label_apply labels_sinhala_a1.json labels_tamil_a2.json --write    # also corrects data/validated

Report: how many of the old labels a person kept (precision), how many of the person's labels were there before (recall), and
the share of prompts that needed a change, with a 95% interval. When two people checked the same prompts, the agreement
between them is reported too, and the first file given decides.

--write puts the person's labels into the records. "Labels are right" -> human_verified; "text is broken" -> human_rejected,
so the splits leave the prompt out; "not sure" changes nothing. Everything is checked before the first file is written.
Answers for a prompt whose text or labels changed after the page was made are refused.

The person's answer always decides. data/review/test/rulings.json ({id: {fingerprint, labels, reason}}) holds labels that were worked out
from lists made with an AI tool. They never change an answer: the report only lists the prompts where the person chose something else.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import utc_now
from ..detect.evaluate import prf
from ..pii_data.record import detect_scripts, iter_jsonl, validate_record
from .label_review import TYPES, fingerprint, type_of

MARK = "human_label"
ENDS = {"ok", "broken", "unsure"}


def interval(k: int, n: int) -> list[float] | None:
    """95% Wilson interval of a share."""
    if not n:
        return None
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((mid - half) / (1 + z * z / n), 3), round((mid + half) / (1 + z * z / n), 3)]


def _new_span(text: str, start: int, end: int, kind: str) -> dict:
    value, label, sub = text[start:end], kind, None
    if kind == "NIC":
        label, sub = "ID_NUMBER", "NIC_OLD" if re.search(r"[VvXx]\s*$", value) else "NIC_NEW"
    elif kind == "CREDIT_CARD":
        sub = "CVV" if len(re.sub(r"\D", "", value)) <= 4 else "NUMBER"
    elif kind == "VEHICLE_NUMBER":
        sub = "CHASSIS" if len(re.sub(r"\W", "", value)) >= 11 else "PLATE"
    return {"start": start, "end": end, "label": label, "subtype": sub, "value": value, "source_labels": [MARK],
            "script": (detect_scripts(value) or [None])[0]}


def corrected(rec: dict, labels: list[list]) -> list[dict]:
    """The record's spans after the review. An unchanged label keeps everything it had; moved edges keep subtype and owner."""
    out = []
    for start, end, kind in sorted(labels):
        old = [s for s in rec["spans"] if s["start"] < end and start < s["end"] and type_of(s) == kind]
        exact = next((s for s in old if (s["start"], s["end"]) == (start, end)), None)
        if exact:
            out.append(exact)
            continue
        span = _new_span(rec["text"], start, end, kind)
        if old:
            span |= {k: old[0][k] for k in ("subtype", "entity_id") if k in old[0]}
            span["source_labels"] = [*(old[0].get("source_labels") or []), MARK]
        out.append(span)
    return out


def check(answers: dict, records: dict[str, dict]) -> None:
    for rid, a in answers["records"].items():
        if rid not in records:
            raise ValueError(f"{rid} is not in the test split")
        if a["fingerprint"] != fingerprint(records[rid]):
            raise ValueError(f"{rid}: the prompt or its labels changed after the page was made")
        n = len(records[rid]["text"])
        if a["end"] not in ENDS or any(not 0 <= s < e <= n or t not in TYPES for s, e, t in a["labels"]):
            raise ValueError(f"{rid}: the answer is damaged")


def check_rulings(rulings: dict, records: dict[str, dict]) -> None:
    check({"records": {rid: {**x, "end": "ok"} for rid, x in rulings.items()}}, records)


def applied(rec: dict | None, ruling: dict) -> bool:
    """A person's answer already changed this prompt, so the ruling belongs to its older version."""
    return bool(rec) and rec["validation"]["status"] == "human_verified" and ruling["fingerprint"] != fingerprint(rec)


def against_rulings(answers: list[dict], rulings: dict) -> dict:
    """Where a person's answer differs from the ruling. For information only: the answers stay as they are."""
    differs, seen = [], set()
    for a in answers:
        for rid, x in a["records"].items():
            if rid not in rulings:
                continue
            seen.add(rid)
            rule = rulings[rid]
            if x["end"] != "ok" or _set(x["labels"]) != _set(rule["labels"]):
                differs.append({"id": rid, "annotator": a["annotator"], "end": x["end"], "person": x["labels"],
                                "ruling": rule["labels"], "reason": rule["reason"]})
    return {"answered": len(seen), "not_answered": sorted(set(rulings) - seen), "person_chose_otherwise": differs}


def _set(labels: list) -> set:
    return {(s, e, t) for s, e, t in labels}


def quality(answers: list[dict], records: dict[str, dict]) -> dict:
    """Old labels against the person's labels, over the prompts that ended with "labels are right"."""
    tp, fp, fn, ends, changed, seen = Counter(), Counter(), Counter(), Counter(), 0, set()
    for a in answers:
        for rid, x in a["records"].items():
            if rid in seen:
                continue
            seen.add(rid)
            ends[x["end"]] += 1
            if x["end"] != "ok":
                continue
            old, new = {(s["start"], s["end"], type_of(s)) for s in records[rid]["spans"]}, _set(x["labels"])
            changed += old != new
            for box, spans in ((tp, old & new), (fp, old - new), (fn, new - old)):
                box.update(t for *_, t in spans)
    ok = ends["ok"]
    return {"prompts": len(seen), "answers": dict(ends), "prompts_changed": changed,
            "share_changed": round(changed / ok, 3) if ok else None, "share_changed_95": interval(changed, ok),
            "labels": prf(sum(tp.values()), sum(fp.values()), sum(fn.values())),
            "by_type": {t: prf(tp[t], fp[t], fn[t]) for t in TYPES if tp[t] + fp[t] + fn[t]}}


def agreement(a: dict, b: dict) -> dict | None:
    """How well two people agree on the prompts both ended with "labels are right": F1 of one against the other."""
    both = [r for r, x in a["records"].items() if x["end"] == "ok" and b["records"].get(r, {}).get("end") == "ok"]
    if not both:
        return None
    tp = fp = fn = same = 0
    for r in both:
        x, y = _set(a["records"][r]["labels"]), _set(b["records"][r]["labels"])
        tp, fp, fn, same = tp + len(x & y), fp + len(y - x), fn + len(x - y), same + (x == y)
    return {"annotators": [a["annotator"], b["annotator"]], "prompts": len(both), "prompts_identical": same,
            "f1": prf(tp, fp, fn)["f1"]}


def write(folder: Path, answers: list[dict], date: str) -> dict:
    """Put the first answer for each prompt into data/validated. Nothing is written if one record would be invalid."""
    todo: dict[str, tuple[dict, dict]] = {}
    for a in answers:
        for rid, x in a["records"].items():
            if x["end"] != "unsure":
                todo.setdefault(rid, (a, x))
    files, found, stats = {}, set(), Counter()
    for path in sorted(folder.rglob("*.jsonl")):
        if path.name.endswith("rejected.jsonl"):
            continue
        rows, hit = list(iter_jsonl(path)), False
        for r in rows:
            if r["id"] not in todo:
                continue
            a, x = todo[r["id"]]
            if fingerprint(r) != x["fingerprint"]:
                raise ValueError(f"{r['id']}: data/validated holds another version of this prompt")
            found.add(r["id"])
            edited, v = False, r.setdefault("validation", {})
            if x["end"] == "ok" and v.get("status") == "human_verified" and corrected(r, x["labels"]) == r["spans"] \
                    and any(h.get("annotator") == a["annotator"] and h.get("verdict") == "ok" for h in v.get("human") or []):
                stats["already_there"] += 1         # a second file of the same person repeats this answer
                continue
            hit = True
            if x["end"] == "ok":
                spans = corrected(r, x["labels"])
                edited = spans != r["spans"]
                r["spans"] = spans
                if any(s["label"] in ("BANK_ACCOUNT", "CREDIT_CARD", "VEHICLE_NUMBER") for s in spans):
                    r["label_set"] = "v2"
            v["status"] = "human_verified" if x["end"] == "ok" else "human_rejected"
            v.setdefault("human", []).append({"annotator": a["annotator"], "verdict": "ok" if x["end"] == "ok" else "reject",
                                              "edited": edited, "notes": x.get("note") or "", "sheet": f"test_{a['sheet']}", "date": date})
            stats.update({v["status"]: 1, "edited": edited})
            if errors := validate_record(r):
                raise ValueError(f"{r['id']}: {errors}")
        if hit:
            files[path] = rows
    if missing := set(todo) - found:
        raise ValueError(f"{len(missing)} prompts are not in {folder}, for example {sorted(missing)[0]}")
    for path, rows in files.items():
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        tmp.replace(path)
    return {**stats, "files_changed": len(files)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", type=Path, nargs="+")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    records = {r["id"]: r for r in iter_jsonl(data_root() / "splits" / "sri_lankan" / "test.jsonl")}
    answers = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.answers]
    for a in answers:
        check(a, records)
    pairs = [x for i, a in enumerate(answers) for b in answers[i + 1:] if (x := agreement(a, b))]
    path = data_root() / "review" / "test" / "rulings.json"
    rulings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rulings = {i: x for i, x in rulings.items() if not applied(records.get(i), x)}
    check_rulings(rulings, records)
    report = {"date": utc_now(), "all": quality(answers, records), "agreement": pairs, "rulings_for_information": against_rulings(answers, rulings),
              **{f"{a['sheet']}_{a['annotator']}": quality([a], records) for a in answers}}
    if args.write:
        report["written"] = write(data_root() / "validated" / "sri_lankan", answers, utc_now()[:10])
    out = data_root() / "review" / "test" / "report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
