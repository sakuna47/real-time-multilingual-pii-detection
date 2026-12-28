"""SHAP study for the thesis: does XLM-R read the words around a value, or only the value?

    python -m src.detect.explain_study run --part 1/2        # and 2/2 beside it, about 6 minutes, then:
    python -m src.detect.explain_study report

Validate only, never test. A fixed sample (ordered by a hash of the record id), three groups:

  correct     answers of the full detector in which XLM-R took part and that are exactly right: every type x way of writing
  lookalike   numbers that are not personal data and were rightly left alone: 12-digit invoice numbers (scored as NIC) and
              reference numbers written like a phone number (scored as PHONE)
  mistake     answers of XLM-R where the prompt has no personal data at that place

Check of the explanations themselves: hide the 3 words with the largest positive share and, for comparison, 3 other words by chance.
If SHAP points at the words that matter, the first must cost much more score.

Output in data/results/shap: numbers and positions only, no text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from statistics import mean, median

from ..common.paths import path
from ..ner.errors import load_predictions
from ..ner.shortcut import variety
from ..pii_data.record import iter_jsonl
from .evaluate_merge import gold_all
from .explain import EXPLAIN_VERSION, Explainer, crop, hide
from .merge import merge, type_of
from .regex_engine import detect

TYPES = ("PERSON", "ADDRESS", "LOCATION", "DOB", "NIC", "PHONE", "BANK_ACCOUNT", "PASSWORD", "USERNAME", "ID_NUMBER")
EACH, LOOKALIKES, MISTAKES = 3, 15, 30
OUT = ("results", "shap")
PHONE = re.compile(r"0\d{9}")


def writing(rec: dict) -> str:
    """Three ways of writing: Sinhala letters, Tamil letters, Latin letters (Singlish and Tanglish)."""
    v = variety(rec)
    return "latin" if v.endswith("-rom") else "sinhala" if v.startswith("si") else "tamil"


def cases(records: list[dict], saved: dict) -> list[dict]:
    """[{group, id, start, end, type, writing}]"""
    out, count = [], defaultdict(int)

    def add(group, rec, start, end, kind, limit, *key):
        if count[group, *key] < limit:
            count[group, *key] += 1
            out.append({"group": group, "id": rec["id"], "start": start, "end": end, "type": kind, "writing": writing(rec)})
            return True
        return False

    for rec in sorted(records, key=lambda r: hashlib.sha256(("shap" + r["id"]).encode()).hexdigest()):
        text, gold = rec["text"], gold_all(rec)
        found = merge(text, detect(text, 0), saved[rec["id"]])
        for d in found:
            here = (d.start, d.end, type_of(d))
            if d.layer == "L1":
                continue
            if here in gold and here[2] in TYPES:
                if add("correct", rec, *here, EACH, here[2], writing(rec)):
                    break                                             # one per prompt
            elif not any(d.start < b and a < d.end for a, b, _ in gold):
                add("mistake", rec, *here, MISTAKES)
        for x in rec.get("distractors") or []:
            value = text[x["start"]:x["end"]]
            kind = "NIC" if x["kind"] == "invoice_number" and re.fullmatch(r"\d{12}", value) else "PHONE" if PHONE.fullmatch(value) else None
            if kind and not any(d.start < x["end"] and x["start"] < d.end for d in found):
                add("lookalike", rec, x["start"], x["end"], kind, LOOKALIKES, kind)
    return out


def hiding(explain: Explainer, text: str, case: dict, e: dict) -> tuple[float, float] | None:
    """Score lost by hiding the 3 most helpful words, and by hiding 3 others (mean of 5 random choices)."""
    a, b = case["start"], case["end"]
    left, right = crop(text, a, b)
    part, value = text[left:right], (a - left, b - left)
    words = [((w["start"] - left, w["end"] - left), w["share"]) for w in e["words"]]
    top = [w for w, s in sorted(words, key=lambda w: -w[1])[:3] if s > 0]
    rest = [w for w, _ in words if w not in top]
    if len(top) < 3 or len(rest) < 3:
        return None
    rng = random.Random(case["id"])
    items = []
    for chosen in [top] + [rng.sample(rest, 3) for _ in range(5)]:
        spans = sorted([value, *chosen])
        items.append(hide(part, spans, [s == value for s in spans], explain.mask, value))
    top_score, *others = explain.scores(items, case["type"])
    return e["score"] - top_score, e["score"] - mean(others)


def run(part: int, of: int, model: str) -> None:
    import torch

    from ..ner.predict import Tagger
    torch.set_num_threads(4)
    records = {r["id"]: r for r in iter_jsonl(path("splits", "sri_lankan", "dev.jsonl"))}
    todo = cases(list(records.values()), load_predictions(path("results", "ner", "predictions", f"{model}_validate.jsonl")))[part - 1::of]
    explain, began = Explainer(Tagger.load(path("models", model))), time.perf_counter()
    with open(path(*OUT, f"part{part}.jsonl", mkdir=True), "w", encoding="utf-8") as f:
        for c in todo:
            text = records[c["id"]]["text"]
            e = explain(text, c["start"], c["end"], c["type"])
            f.write(json.dumps({**c, **e, "hiding": hiding(explain, text, c, e), "model": model}) + "\n")
            f.flush()
    print(f"part {part}: {len(todo)} values, {time.perf_counter() - began:.0f} s", flush=True)


def summary(rows: list[dict]) -> dict:
    """Means over the values. `words` = sum of the shares of all words; `decided_by_words` = the words have the larger share."""
    words = [sum(w["share"] for w in r["words"]) for r in rows]
    return {"n": len(rows), "score": round(mean(r["score"] for r in rows), 3), "value_only": round(mean(r["value_only"] for r in rows), 3),
            "words_only": round(mean(r["words_only"] for r in rows), 3), "share_value": round(mean(r["value"] for r in rows), 3),
            "share_words": round(mean(words), 3), "decided_by_words": sum(w > r["value"] for w, r in zip(words, rows)),
            "value_alone_enough": sum(r["value_only"] >= .85 for r in rows)}


def hidden(rows: list[dict]) -> dict:
    pairs = [r["hiding"] for r in rows if r["hiding"]]
    return {"n": len(pairs), "top3": round(mean(t for t, _ in pairs), 3), "random3": round(mean(o for _, o in pairs), 3),
            "top3_costs_more": sum(t > o for t, o in pairs)} if pairs else {"n": 0}


def report() -> dict:
    rows = [json.loads(x) for p in sorted(path(*OUT).glob("part*.jsonl")) for x in open(p, encoding="utf-8")]
    by = lambda *keys: defaultdict(list, {k: [r for r in rows if tuple(r[x] for x in keys) == k] for k in sorted({tuple(r[x] for x in keys) for r in rows})})  # noqa: E731
    out = {"explain": EXPLAIN_VERSION, "model": rows[0]["model"], "values": len(rows), "runs_per_value_median": median(r["runs"] for r in rows),
           "largest_gap_in_the_sum": max(abs(r["score"] - r["base"] - r["value"] - sum(w["share"] for w in r["words"])) for r in rows),
           "groups": {k[0]: summary(v) for k, v in by("group").items()},
           "types": {f"{k[0]} {k[1]}": summary(v) for k, v in by("group", "type").items()},
           "writing": {k[1]: summary(v) for k, v in by("group", "writing").items() if k[0] == "correct"},
           "hiding": {k[0]: hidden(v) for k, v in by("group").items() if k[0] != "lookalike"}}
    path(*OUT, "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def chart(r: dict):
    """results/shap/shap_study.png: what the words do, and whether SHAP names the right ones."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, colours = "#191919", "#666666", ("#257de0", "#f47230")
    rows = [("Real phone\nnumbers", "correct PHONE"), ("Look-alike\nphone numbers", "lookalike PHONE"), ("Real NIC\nnumbers", "correct NIC"),
            ("Look-alike\nNIC numbers", "lookalike NIC")]
    hiding = [("Correct answers", "correct"), ("Mistakes", "mistake")]
    panels = [("The words around a number stop false alarms", "Mean model score for this type",
               [f"{t}\n(n = {r['types'][k]['n']})" for t, k in rows],
               {"The 10 nearest words hidden": [r["types"][k]["value_only"] for _, k in rows], "Whole text visible": [r["types"][k]["score"] for _, k in rows]}),
              ("SHAP points at the words that matter", "Mean score lost",
               [f"{t}\n(n = {r['hiding'][k]['n']})" for t, k in hiding],
               {"The 3 top SHAP words hidden": [r["hiding"][k]["top3"] for _, k in hiding], "3 other words hidden": [r["hiding"][k]["random3"] for _, k in hiding]})]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), width_ratios=[1.75, 1], facecolor="white")
    for ax, (title, unit, names, series) in zip(axes, panels):
        for i, (name, values) in enumerate(series.items()):
            at = [x + (i - .5) * .34 for x in range(len(names))]
            ax.bar(at, values, .31, color=colours[i], label=name, zorder=2)
            for x, v in zip(at, values):
                ax.text(x, v + .015, f"{v:.2f}", ha="center", color=ink, fontsize=10)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=34)
        ax.set_xticks(range(len(names)), names, color=ink)
        ax.set_ylabel(unit, color=soft)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.tick_params(length=0, labelcolor=soft)
        ax.tick_params(axis="x", labelcolor=ink)
        ax.grid(axis="y", color="#e6e6e6", linewidth=.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1), ncols=2, frameon=False, handlelength=1, handleheight=1, columnspacing=1.4)
    fig.text(.01, .012, f"XLM-R ({r['model']}), {r['values']} values from the validate split. The look-alike numbers are ones the detector rightly left alone.", color=soft, fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1), w_pad=3)
    out = path(*OUT, "shap_study.png")
    fig.savefig(out, dpi=170)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=["run", "report"])
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--model", default="xlmr_b3")
    a = ap.parse_args()
    if a.do == "run":
        run(*map(int, a.part.split("/")), a.model)
    else:
        r = report()
        print("chart:", chart(r))
        print({k: v for k, v in r.items() if not isinstance(v, dict)})
        for part in ("groups", "types", "writing", "hiding"):
            print(f"\n{part}")
            for k, v in r[part].items():
                print(f"  {k:24}", "  ".join(f"{x} {y}" for x, y in v.items()))
