"""Compare our detector with ready-made tools: Presidio, spaCy (multilingual) and GLiNER (zero-shot).

    .venv-baselines/Scripts/python.exe -m src.detect.baselines run gliner train validate validate_mixed     # saves the tool's answers
    .venv/Scripts/python.exe -m src.detect.baselines compare validate validate_mixed --out data/results/baselines/report.json

The tools live in their own environment (requirements-baselines.txt), so they cannot change the versions our model uses.

Fairness rules
- Same prompts and same scoring for every system. The test split is refused until it is frozen.
- Each tool gets its own score limit, chosen on a sample of **train** (`TUNE`), never on the split that is reported.
- Two scores: `exact` (start, end and type) and `overlap` (same type, any shared character, one to one), because the tools
  cut names and addresses differently from our rules.
- NIC and other ID numbers count as one type here, for every system: the tools may find a NIC but have no name for it.
- `any_type` ignores the type: was the value found at all? For masking that matters most.
- `own_types` scores a tool only on the types it can find at all, for example spaCy only on PERSON and LOCATION.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from ..common.paths import data_root
from ..pii_data.record import iter_jsonl
from ..validate.refresh_test import require_frozen
from .evaluate import prf

FILES = {"train": "sri_lankan/train.jsonl", "validate": "sri_lankan/dev.jsonl", "validate_mixed": "sri_lankan_mixed/validate_mixed.jsonl",
         "test": "sri_lankan/test.jsonl", "test_mixed": "sri_lankan_mixed/test_mixed.jsonl", "english_validate": "english_pii/validate.jsonl",
         "english_lk_validate": "english_lk/validate.jsonl"}
TUNE = 500                                                       # train prompts used to choose a tool's score limit
GRID = (0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)

PRESIDIO = {"PERSON": "PERSON", "PHONE_NUMBER": "PHONE", "EMAIL_ADDRESS": "EMAIL", "IP_ADDRESS": "IP_ADDRESS", "LOCATION": "LOCATION",
            "CREDIT_CARD": "CREDIT_CARD", "US_BANK_NUMBER": "BANK_ACCOUNT", "IBAN_CODE": "BANK_ACCOUNT", "US_SSN": "ID_NUMBER",
            "US_ITIN": "ID_NUMBER", "US_PASSPORT": "ID_NUMBER", "US_DRIVER_LICENSE": "ID_NUMBER"}
SPACY = {"PER": "PERSON", "PERSON": "PERSON", "LOC": "LOCATION", "GPE": "LOCATION"}
GLINER = {"person": "PERSON", "phone number": "PHONE", "email address": "EMAIL", "ip address": "IP_ADDRESS", "address": "ADDRESS",
          "city": "LOCATION", "date of birth": "DOB", "national id number": "NIC", "passport number": "ID_NUMBER",
          "driver's license number": "ID_NUMBER", "tax identification number": "ID_NUMBER", "bank account number": "BANK_ACCOUNT",
          "credit card number": "CREDIT_CARD", "cvv": "CREDIT_CARD", "license plate number": "VEHICLE_NUMBER",
          "vehicle identification number": "VEHICLE_NUMBER", "username": "USERNAME", "password": "PASSWORD"}
MAPS = {"presidio": PRESIDIO, "spacy": SPACY, "gliner": GLINER}
MODELS = {"presidio": "en_core_web_lg", "spacy": "xx_ent_wiki_sm", "gliner": "urchade/gliner_multi_pii-v1"}

# GLiNER reads at most 384 of its own words. It splits a Sinhala or Tamil word at every vowel sign, so prompts reach that soon.
WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
MAX_WORDS = 300


def pieces(text: str, limit: int = MAX_WORDS) -> list[tuple[int, str]]:
    """(offset, piece) with at most `limit` GLiNER words each; cut at a line end if there is one, else at a space."""
    out, start = [], 0
    while True:
        words = [m.end() for _, m in zip(range(limit + 1), WORD.finditer(text, start))]
        if len(words) <= limit:
            if text[start:].strip():
                out.append((start, text[start:]))
            return out
        last = words[limit - 1]
        line, space = text.rfind("\n", start + 1, last), max(text.rfind(c, start + 1, last) for c in " \t\n")
        cut = line if line > start + (last - start) // 2 else space if space > start else last
        out.append((start, text[start:cut]))
        start = cut


def resolve(spans: list[dict]) -> list[dict]:
    """No overlapping answers: the higher score wins, then the longer span (as Presidio's own anonymizer does)."""
    kept: list[dict] = []
    for s in sorted(spans, key=lambda s: (-s["score"], s["start"] - s["end"], s["start"])):
        if all(s["end"] <= k["start"] or k["end"] <= s["start"] for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s["start"])


def _span(start: int, end: int, label: str, score: float) -> dict:
    return {"start": start, "end": end, "label": label, "score": round(float(score), 4)}


def load_tool(name: str) -> Callable[[str], list[dict]]:
    if name == "spacy":
        import spacy
        nlp = spacy.load(MODELS[name])
        return lambda t: [_span(e.start_char, e.end_char, SPACY[e.label_], 1.0) for e in nlp(t).ents if e.label_ in SPACY]
    if name == "presidio":
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_analyzer.predefined_recognizers import PhoneRecognizer
        engine = AnalyzerEngine(nlp_engine=NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": MODELS[name]}]}).create_engine())
        engine.registry.remove_recognizer("PhoneRecognizer")
        engine.registry.add_recognizer(PhoneRecognizer(supported_regions=("LK", "US", "GB", "IN")))     # help it with local numbers
        return lambda t: resolve([_span(r.start, r.end, PRESIDIO[r.entity_type], r.score)
                                  for r in engine.analyze(t, language="en") if r.entity_type in PRESIDIO])
    if name == "gliner":
        from gliner import GLiNER
        model, labels = GLiNER.from_pretrained(MODELS[name]), list(GLINER)
        return lambda t: resolve([_span(o + e["start"], o + e["end"], GLINER[e["label"]], e["score"])
                                  for o, p in pieces(t) for e in model.predict_entities(p, labels, threshold=0.1, flat_ner=True)])
    raise ValueError(name)


def pick(records: list[dict], n: int | None) -> list[dict]:
    """A fixed random part of the records, the same on every PC and for every tool."""
    return sorted(records, key=lambda r: hashlib.sha256(f"baselines:{r['id']}".encode()).hexdigest())[:n]


def answers_file(name: str, split: str, part: str = "") -> Path:
    return data_root() / "results" / "baselines" / f"{name}_{split}{part and '.part' + part.replace('/', 'of')}.jsonl"


def saved_answers(name: str, split: str) -> dict[str, dict]:
    """{id: answer} from the file of a whole run and the files of its parts."""
    whole = answers_file(name, split)
    return {r["id"]: r for p in (whole, *sorted(whole.parent.glob(f"{name}_{split}.part*.jsonl"))) if p.exists() for r in iter_jsonl(p)}


def run(name: str, split: str, records: list[dict], part: str = "") -> None:
    """Append the tool's answers; prompts already answered are skipped, so an interrupted run continues.
    `part` "2/3" does every third prompt, so that parts can run side by side, each with its own file."""
    path = answers_file(name, split, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = saved_answers(name, split).keys()
    if part:
        i, n = map(int, part.split("/"))
        records = records[i - 1::n]
    todo = [r for r in records if r["id"] not in done]
    tool, start = load_tool(name) if todo else None, time.perf_counter()
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(todo, 1):
            f.write(json.dumps({"id": r["id"], "spans": tool(r["text"])}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0 or i == len(todo):
                print(f"{name} {split} {part}: {i}/{len(todo)}, {(time.perf_counter() - start) / i:.2f} s per prompt", flush=True)


def latency(name: str, records: list[dict]) -> dict:
    """Milliseconds per prompt, one prompt at a time; run it while nothing else is running."""
    tool, ms = load_tool(name), []
    for r in records[:3]:
        tool(r["text"])                                                                        # warm up
    for r in records:
        t0 = time.perf_counter()
        tool(r["text"])
        ms.append((time.perf_counter() - t0) * 1000)
    ms.sort()
    return {"prompts": len(ms), "median": round(ms[len(ms) // 2], 1), "p95": round(ms[int(len(ms) * .95)], 1)}


def matches(gold: list[tuple], pred: list[tuple]) -> int:
    """Gold spans that share a character with an answer of the same type; every answer counts once."""
    n, used = 0, set()
    for s, e, k in sorted(gold):
        hit = next((p for p in sorted(pred) if p not in used and p[2] == k and p[0] < e and s < p[1]), None)
        if hit:
            used.add(hit)
            n += 1
    return n


def overlap(records: list[dict], spans: list[list[dict]], gold_of: Callable, types: set[str] | None = None) -> dict:
    tp = np = ng = 0
    for r, found in zip(records, spans):
        gold = {g for g in gold_of(r) if types is None or g[2] in types}
        pred = {(s["start"], s["end"], s["label"]) for s in found if types is None or s["label"] in types}
        tp, np, ng = tp + matches(gold, pred), np + len(pred), ng + len(gold)
    return prf(tp, np - tp, ng - tp)


def one_id_type(gold: list[tuple]) -> list[tuple]:
    return [(s, e, "ID_NUMBER" if k == "NIC" else k) for s, e, k in gold]


def renamed(spans: list[dict], label: str | None = None) -> list[dict]:
    """The answers with NIC as ID_NUMBER, or all with the same `label`."""
    return [{**s, "label": label or ("ID_NUMBER" if s["label"] == "NIC" else s["label"])} for s in spans]


def above(spans: list[dict], limit: float) -> list[dict]:
    return [s for s in spans if s["score"] >= limit]


def best_limit(records: list[dict], saved: dict[str, list[dict]], gold_of: Callable) -> float:
    return max(GRID, key=lambda g: (overlap(records, [above(saved[r["id"]], g) for r in records], gold_of)["f1"], -g))


def one_id_types(tool: str) -> set[str]:
    """The types a tool can find, with NIC counted as ID_NUMBER."""
    return {"ID_NUMBER" if t == "NIC" else t for t in MAPS[tool].values()}


def compare(splits: list[str], tools: list[str], model: str) -> dict:
    from ..ner.errors import analyse, load_predictions
    from ..ner.predict import score
    from .evaluate_merge import ALL_TYPES, answers, gold_all

    def gold_of(rec: dict) -> list[tuple]:
        return one_id_type(gold_all(rec))

    def gold_any(rec: dict) -> list[tuple]:
        return [(s, e, "PII") for s, e, _ in gold_all(rec)]

    all_types = [t for t in ALL_TYPES if t != "NIC"]

    def load(split: str) -> dict[str, dict]:
        return {r["id"]: r for r in iter_jsonl(data_root() / "splits" / FILES[split])}

    train, limits = load("train"), {}
    for t in tools:
        saved = {i: renamed(x["spans"]) for i, x in saved_answers(t, "train").items()}
        limits[t] = best_limit([train[i] for i in saved], saved, gold_of)
    result: dict = {"limits": limits, "tune_prompts": TUNE, "models": {t: MODELS[t] for t in tools}, "our_model": model, "types": all_types}
    for split in splits:
        require_frozen(split)
        records = load(split)
        saved = {t: {i: x["spans"] for i, x in saved_answers(t, split).items()} for t in tools}
        ids = [i for i in records if all(i in s for s in saved.values())]
        rows = [records[i] for i in ids]
        ours = answers(rows, load_predictions(data_root() / "results" / "ner" / "predictions" / f"{model}_{split}.jsonl"))
        systems = {**{t: [above(saved[t][i], limits[t]) for i in ids] for t in tools}, **ours}
        result[split] = {"prompts": len(rows), "of": len(records), "systems": {}}
        for name, found in systems.items():
            found = [renamed(x) for x in found]
            types = {t for t in all_types if name not in MAPS or t in one_id_types(name)}
            own = score(rows, [[s for s in x if s["label"] in types] for x in found],
                        lambda r, t=types: [g for g in gold_of(r) if g[2] in t], [k for k in all_types if k in types])
            more, _ = analyse(rows, {r["id"]: x for r, x in zip(rows, found)}, gold_of=gold_of)
            result[split]["systems"][name] = {
                **score(rows, found, gold_of, all_types), "overlap": overlap(rows, found, gold_of),
                "any_type": overlap(rows, [renamed(x, "PII") for x in found], gold_any),
                "own_types": {"types": sorted(types), "exact": own["micro"], "overlap": overlap(rows, found, gold_of, types)},
                "prompts": more["prompts"], "values_missed_completely": more["values_missed_completely"]}
    return result


def show(result: dict, split: str) -> None:
    r = result[split]
    print(f"\n{split}: {r['prompts']} of {r['of']} prompts; score limits from train: {result['limits']}")
    print(f"{'':10}{'P':>7}{'R':>7}{'F1':>7}{'overlapF1':>11}{'any type':>10}{'ownF1':>8}{'own overlap':>13}{'look-alikes':>13}{'clean flagged':>15}")
    for name, x in r["systems"].items():
        looks = x["hard_negatives"] if x["hard_negatives"]["records"] else x.get("mixed", {})
        m, p = x["micro"], Counter(x["prompts"])
        print(f"{name:10}{m['precision']:7.3f}{m['recall']:7.3f}{m['f1']:7.3f}{x['overlap']['f1']:11.3f}{x['any_type']['f1']:10.3f}{x['own_types']['exact']['f1']:8.3f}"
              f"{x['own_types']['overlap']['f1']:13.3f}{str(looks.get('with_detection', looks.get('flagged'))) + '/' + str(looks.get('records', looks.get('lookalikes'))):>13}"
              f"{str(p['fp']) + '/' + str(p['fp'] + p['tn']):>15}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("tool", choices=MAPS)
    a.add_argument("splits", nargs="+", choices=FILES)
    a.add_argument("--sample", type=int, help="only a fixed random part of each split (train is always cut to %d)" % TUNE)
    a.add_argument("--part", default="", metavar="I/N", help="only this part of the prompts, to run parts side by side")
    c = sub.add_parser("latency")
    c.add_argument("tool", choices=MAPS)
    b = sub.add_parser("compare")
    b.add_argument("splits", nargs="+", choices=[s for s in FILES if s != "train"])
    b.add_argument("--tools", nargs="+", choices=MAPS, default=list(MAPS))
    b.add_argument("--model", default="xlmr_b3")
    b.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        for split in args.splits:
            require_frozen(split)
            records = list(iter_jsonl(data_root() / "splits" / FILES[split]))
            run(args.tool, split, pick(records, min(TUNE, args.sample or TUNE) if split == "train" else args.sample), args.part)
        return 0
    if args.cmd == "latency":
        print(args.tool, latency(args.tool, pick(list(iter_jsonl(data_root() / "splits" / FILES["validate"])), 60)))
        return 0
    result = compare(args.splits, args.tools, args.model)
    for split in args.splits:
        show(result, split)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
