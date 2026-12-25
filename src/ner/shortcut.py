"""Does XLM-R read the words around a number, or only recognise the style of a look-alike record?

    python -m src.ner.shortcut data/models/xlmr_b data/splits/sri_lankan/dev.jsonl --test lookalike_in_pii
    python -m src.ner.shortcut data/models/xlmr_b data/splits/sri_lankan/dev.jsonl --test pii_in_lookalike

In the dataset every record without PII is a hard negative: a short prompt plus one clause with a look-alike
number. A model could score well there by recognising that style. Each test breaks the link between style and
answer, using only text that is already in the split:

- lookalike_in_pii: the look-alike clause is added to the end of a record that has PII. The look-alike must
  still be ignored.
- pii_in_lookalike: a sentence with a real phone, NIC or bank account replaces the look-alike clause
  (`alone`), or stands before it (`with_lookalike`). The real value must still be found.
- controls: what else could explain the first test? The same look-alike clause after its own prompt on a new line
  (`own_prompt_newline`), after several prompts without PII, as long as a PII record (`long_without_pii`), and after
  a PII record on the same line (`pii_same_line`).

Never run this on the test split before it is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..detect.regex_engine import detect
from ..pii_data.record import iter_jsonl
from .data import gold_spans

NUMBERS = ("PHONE", "NIC", "BANK_ACCOUNT")
SENTENCE_END = re.compile(r"[.?!\n]+\s+|\n")


def _order(recs: list[dict]) -> list[dict]:
    return sorted(recs, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())


def variety(rec: dict) -> str:
    return (rec.get("ext") or {}).get("variety") or rec["language"]["primary"]


def split_negative(rec: dict) -> tuple[str, str, int, int]:
    """(prompt, look-alike clause, start and end of the number inside the clause)"""
    text, d = rec["text"], rec["distractors"][0]
    cut = max((m.end() for m in SENTENCE_END.finditer(text, 0, d["start"])), default=0)
    return text[:cut].rstrip(), text[cut:], d["start"] - cut, d["end"] - cut


def value_sentences(rec: dict, longest: int = 160) -> list[tuple[str, int, int, str]]:
    """Sentences of a record that hold exactly one PII value, a number: (sentence, start, end, type)"""
    text, gold, out, a = rec["text"], gold_spans(rec), [], 0
    for b in [m.end() for m in SENTENCE_END.finditer(text)] + [len(text)]:
        inside = [g for g in gold if g[0] < b and a < g[1]]
        if len(inside) == 1 and inside[0][2] in NUMBERS and a <= inside[0][0] and inside[0][1] <= b and b - a <= longest:
            s, e, k = inside[0]
            # a sentence that is little more than the number gives no words to read
            if sum(c.isalpha() for c in text[a:s] + text[e:b]) >= 8:
                out.append((text[a:b].rstrip(), s - a, e - a, k))
        a = b
    return out


def _pairs(records: list[dict], n: int) -> list[tuple[dict, dict]]:
    """(hard negative, PII record of the same variety), the kinds of look-alike taking turns"""
    by_var, kinds = defaultdict(list), defaultdict(list)
    for r in _order(records):
        if "hard_negative" in r["tags"]:
            kinds[r["ext"]["distractor_kind"]].append(r)
        elif gold_spans(r) and len(r["text"]) <= 700:
            by_var[variety(r)].append(r)
    pairs, used = [], Counter()
    for i in range(max(map(len, kinds.values()))):
        for k in sorted(kinds):
            if i < len(kinds[k]) and len(pairs) < n:
                v = variety(kinds[k][i])
                pairs.append((kinds[k][i], by_var[v][used[v] % len(by_var[v])]))
                used[v] += 1
    return pairs


def _case(group: str, head: str, neg: dict, gold: list) -> dict:
    _, clause, s, e = split_negative(neg)
    return {"group": group, "text": head + clause, "number": (len(head) + s, len(head) + e), "gold": gold}


def lookalike_in_pii(records: list[dict], n: int) -> list[dict]:
    return [_case(neg["ext"]["distractor_kind"], host["text"].rstrip() + "\n", neg, gold_spans(host))
            for neg, host in _pairs(records, n)]


def controls(records: list[dict], n: int) -> list[dict]:
    prompts = defaultdict(list)
    for r in _order(records):
        if "hard_negative" in r["tags"] and split_negative(r)[0]:
            prompts[variety(r)].append(split_negative(r)[0])
    cases = []
    for i, (neg, host) in enumerate(_pairs(records, n // 2)):
        own, pool = split_negative(neg)[0], prompts[variety(neg)]
        long, j = own, i
        while len(long) < len(host["text"]) and j < i + 40:
            long, j = long + "\n" + pool[j % len(pool)], j + 1
        cases += [_case("own_prompt_newline", own + "\n", neg, []), _case("long_without_pii", long + "\n", neg, []),
                  _case("pii_same_line", host["text"].rstrip() + " ", neg, gold_spans(host))]
    return cases


def pii_in_lookalike(records: list[dict], n: int) -> list[dict]:
    negs, sents = defaultdict(list), defaultdict(list)
    for r in _order(records):
        if "hard_negative" in r["tags"]:
            negs[variety(r)].append(r)
        else:
            sents[variety(r)] += value_sentences(r)[:1]
    cases = []
    for i in range(max(map(len, sents.values()))):
        for v in sorted(sents):
            if i < len(sents[v]) and negs[v] and len(cases) < 2 * n:
                sentence, s, e, k = sents[v][i]
                prompt, clause, ds, de = split_negative(negs[v][i % len(negs[v])])
                head = prompt + " " if prompt else ""
                text = head + sentence
                gold = [(len(head) + s, len(head) + e, k)]
                cases.append({"group": f"alone {k}", "text": text, "gold": gold, "number": None})
                cases.append({"group": f"with_lookalike {k}", "text": text + "\n" + clause, "gold": gold,
                              "number": (len(text) + 1 + ds, len(text) + 1 + de)})
    return cases


def run(tagger, cases: list[dict]) -> dict:
    flagged, seen, found, touched, gold_n = Counter(), Counter(), Counter(), Counter(), Counter()
    regex_flagged = 0
    missed, wrong = [], []
    for c, pred in zip(cases, tagger.batch([c["text"] for c in cases], 8)):
        spans, g = {(p["start"], p["end"], p["label"]) for p in pred}, c["group"]
        if c["number"]:
            s, e = c["number"]
            hit = [p for p in spans if p[0] < e and s < p[1]]
            seen[g] += 1
            flagged[g] += bool(hit)
            regex_flagged += any(d.start < e and s < d.end for d in detect(c["text"]))
            if hit:
                wrong.append([g, hit[0][2], c["text"][max(0, s - 40):e + 15]])
        for s, e, k in c["gold"]:
            gold_n[g] += 1
            found[g] += (s, e, k) in spans
            touched[g] += any(a < e and s < b and k == k2 for a, b, k2 in spans)
            if (s, e, k) not in spans:
                missed.append([g, k, c["text"][max(0, s - 40):e + 15]])
    n = sum(seen.values())
    return {"cases": len(cases),
            "lookalikes": {"n": n, "flagged": sum(flagged.values()), "flagged_by_regex": regex_flagged,
                           "by_group": {k: f"{flagged[k]}/{v}" for k, v in sorted(seen.items())}},
            "pii": {"n": sum(gold_n.values()), "found_exactly": sum(found.values()), "touched": sum(touched.values()),
                    "by_group": {k: f"{found[k]}/{v}" for k, v in sorted(gold_n.items())}},
            "flagged_examples": wrong[:25], "missed_examples": missed[:25]}


TESTS = {"lookalike_in_pii": lookalike_in_pii, "pii_in_lookalike": pii_in_lookalike, "controls": controls}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("file", type=Path)
    ap.add_argument("--test", choices=sorted(TESTS), required=True)
    ap.add_argument("--n", type=int, default=210)
    ap.add_argument("--threads", type=int, help="CPU threads (when several tests run side by side)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    import torch

    from .predict import Tagger
    if args.threads:
        torch.set_num_threads(args.threads)
    cases = TESTS[args.test](list(iter_jsonl(args.file)), args.n)
    tagger, t0 = Tagger.load(args.model), time.time()
    report = {"test": args.test, "model": args.model.as_posix(), "file": args.file.as_posix(), **run(tagger, cases)}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"{time.time() - t0:.0f} s", file=sys.stderr)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
