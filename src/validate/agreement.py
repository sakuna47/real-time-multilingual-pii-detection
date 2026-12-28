"""Agreement between native speakers: pages to send, and Cohen's kappa from their answers.

    python -m src.validate.agreement build
        -> data/review/agreement/{sinhala_a1,sinhala_a3,tamil_a2,tamil_a4}.html, one file per person
    python -m src.validate.agreement report labels_agreement_sinhala_a1.json labels_agreement_sinhala_a3.json ...

Two native speakers per language mark the same 50 test prompts, each alone. The page shows no labels, no hints and no model answers:
people who start from the same labels agree with them, and so with each other, which makes the kappa too high.
The prompts are the first 50 of the test review sample (random order). AI4Privacy prompts are left out, their licence forbids passing them on.

Kappa needs a fixed list of items that both people judged. Here an item is one word (text between spaces) and the answer is its type, or
"none". Most words are "none" for both, so the report also gives kappa per type, and the F1 of one person's labels against the other's,
which does not count the empty words. The 95% interval comes from drawing prompts again (bootstrap), because words of one prompt belong together.
Only prompts that both people ended with "I marked everything" are used.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import utc_now
from ..detect.evaluate import prf
from ..pii_data.record import iter_jsonl
from .label_apply import check
from .label_review import PAGES, TYPES, fingerprint, render, sample, type_of

PROMPTS = 50
PEOPLE = {"sinhala": ("a1", "a3"), "tamil": ("a2", "a4")}
NONE = "none"
INSTRUCTIONS = """
<div class="help"><p>Thank you for helping with a university research project about protecting personal data in messages to AI chatbots.
All phone numbers, ID numbers and similar details in these texts are made up.</p>
<p class="agree"><b>Please read and tick before you start:</b><br>
<label><input type="checkbox"> I am a native speaker of this language, and I take part voluntarily.</label><br>
<label><input type="checkbox"> I do this alone. I do not discuss my answers with the other person.</label><br>
<label><input type="checkbox"> I do not use ChatGPT, Gemini or any other AI tool or translator.</label><br>
<label><input type="checkbox"> I do not share or publish these texts. My answers may be used in the project without my name.</label></p>
<p><b>What to do:</b></p><ul>
<li>Read the whole text. Select every piece of personal data with the mouse, then choose its type.</li>
<li>Mark it every time it appears, also when the same name comes again.</li>
<li>Wrong choice? Click the green label, then choose another type or "Not personal data".</li>
<li>Then press <b>I marked everything</b>. Some texts have no personal data: press it without marking anything.</li>
<li>If you cannot decide, press <b>Not sure</b>. There are no trick questions, and your own opinion is what we need.</li>
<li>Your work is saved in this browser. At the end press <b>Export</b> and send back the file it downloads.</li></ul></div>"""


def chosen(records: list[dict], language: str) -> list[dict]:
    """The first prompts of the test review sample that may be passed on."""
    review = sample(records, PAGES[language], ai4privacy=language == "sinhala")          # the same call as label_review.main
    return [r for r in review if "ai4privacy" not in (r["origin"].get("dataset") or "").lower()][:PROMPTS]


def word_types(text: str, labels: list[list]) -> list[str]:
    """The type of every word: that of the label covering most of it, or "none"."""
    out = []
    for m in re.finditer(r"\S+", text):
        cover = [(min(e, m.end()) - max(s, m.start()), k) for s, e, k in labels if s < m.end() and m.start() < e]
        out.append(max(cover)[1] if cover else NONE)
    return out


def kappa(pairs: Counter) -> float | None:
    """Cohen's kappa from {(answer of A, answer of B): count}. None when chance alone already gives full agreement."""
    n = sum(pairs.values())
    if not n:
        return None
    a, b = Counter(), Counter()
    for (x, y), c in pairs.items():
        a[x] += c
        b[y] += c
    seen, chance = sum(c for (x, y), c in pairs.items() if x == y) / n, sum(a[k] * b[k] for k in a) / n ** 2
    return None if chance == 1 else (seen - chance) / (1 - chance)


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def compare(texts: dict[str, str], a: dict[str, list], b: dict[str, list], draws: int = 1000) -> dict:
    """Agreement of two sets of labels {id: [[start, end, type]]} over the prompts both have."""
    ids = [i for i in a if i in b]
    words = {i: Counter(zip(word_types(texts[i], a[i]), word_types(texts[i], b[i]))) for i in ids}
    total = sum(words.values(), Counter())
    rng, values = random.Random(0), []
    for _ in range(draws if len(ids) > 1 else 0):
        again = Counter()
        for i in rng.choices(ids, k=len(ids)):
            again.update(words[i])
        if (k := kappa(again)) is not None:
            values.append(k)
    values.sort()
    A, B = ({(i, *x) for i in ids for x in map(tuple, side[i])} for side in (a, b))
    return {"prompts": len(ids), "words": sum(total.values()), "kappa": _round(kappa(total)),
            "kappa_95": [_round(values[int(len(values) * q)]) for q in (.025, .975)] if values else None,
            "same_answer": _round(sum(c for (x, y), c in total.items() if x == y) / max(1, sum(total.values()))),
            "kappa_has_personal_data": _round(kappa(Counter((bool(a[i]), bool(b[i])) for i in ids))),
            "labels_f1": prf(len(A & B), len(B - A), len(A - B))["f1"], "labels": [len(A), len(B)],
            "prompts_identical": sum({tuple(x) for x in a[i]} == {tuple(x) for x in b[i]} for i in ids),
            "kappa_by_type": {t: _round(kappa(sum((Counter({(x == t, y == t): c}) for (x, y), c in total.items()), Counter())))
                              for t in TYPES if any(t in p for p in total)}}


def finished(answers: dict) -> dict[str, list]:
    return {i: x["labels"] for i, x in answers["records"].items() if x["end"] == "ok"}


def report(files: list[dict], records: dict[str, dict]) -> dict:
    out: dict = {"date": utc_now()}
    texts = {i: r["text"] for i, r in records.items()}
    ours = {i: [[s["start"], s["end"], type_of(s)] for s in r["spans"]] for i, r in records.items()}
    for sheet in sorted({f["sheet"] for f in files}):
        people = [f for f in files if f["sheet"] == sheet]
        if len({f["annotator"] for f in people}) != len(people):
            raise ValueError(f"{sheet}: two files have the same code")
        pairs = {}
        for x, y in combinations(people, 2):
            a, b = finished(x), finished(y)
            pairs[f"{x['annotator']} and {y['annotator']}"] = {**compare(texts, a, b), "different": sorted(
                i for i in a if i in b and {tuple(l) for l in a[i]} != {tuple(l) for l in b[i]})}
        out[sheet] = {"between_people": pairs,
                      "answers": {f["annotator"]: dict(Counter(x["end"] for x in f["records"].values())) for f in people},
                      "person_and_our_labels": {f["annotator"]: compare(texts, finished(f), ours) for f in people}}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("report").add_argument("answers", type=Path, nargs="+")
    args = ap.parse_args(argv)
    records = list(iter_jsonl(data_root() / "splits" / "sri_lankan" / "test.jsonl"))
    out = data_root() / "review" / "agreement"
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "build":
        manifest = {}
        for language, codes in PEOPLE.items():
            rows = chosen(records, language)
            manifest[language] = {r["id"]: fingerprint(r) for r in rows}
            for code in codes:
                (out / f"{language}_{code}.html").write_text(render(f"agreement_{language}", rows, code, INSTRUCTIONS), encoding="utf-8")
            print(f"{language}: {len(rows)} prompts, {sum(len(r['text'].split()) for r in rows)} words, for {' and '.join(codes)} ->", out)
        (out / "sample.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return 0
    by_id, files = {r["id"]: r for r in records}, [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.answers]
    for f in files:
        check(f, by_id)
        if not all(f.get("agreed") or [False]):
            raise ValueError(f"{f['annotator']}: the four boxes at the top were not ticked")
    result = report(files, by_id)
    (out / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
