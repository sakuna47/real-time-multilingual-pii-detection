"""Which sex does the text give each person? Used to pick a matching persona when filling.

    hints(masked_text, found, slots, context=(source_text,))  ->  {"p1": True}   # True = female

Two kinds of evidence, from `resources/sl/gender_cues.csv` (Sinhala/Tamil words need native review):
  titles   right next to a person placeholder ("Mrs. {PERSON_1}", "{PERSON_1} මහත්මිය") -> that person
  pronouns/self-descriptions ("she", "ඇය", "அவன்", "female") -> only when the record has one person,
           because with several people we cannot tell who the pronoun refers to
A person gets a hint only when the evidence agrees (or one side outnumbers the other 3:1).
No hint -> the persona's sex stays random, as before.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

CUES_CSV = Path(__file__).resolve().parents[2] / "resources" / "sl" / "gender_cues.csv"
_SPLIT = re.compile(r"[\s.,;:!?()\[\]{}\"'“”‘’*|/\\<>=#_\-]+")
_PLACEHOLDER = re.compile(r"\{[A-Z_]+_\d{1,2}\}")


@lru_cache(maxsize=1)
def cues() -> dict[str, dict[str, str]]:
    """{'pronoun': {word: 'f'|'m'}, 'before': {...}, 'after': {...}} (titles split by side)."""
    out: dict[str, dict[str, str]] = {"pronoun": {}, "before": {}, "after": {}}
    with open(CUES_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            w = row["word"].strip().lower()
            if row["kind"] == "title":
                out[row["position"]][w] = row["gender"]
            else:
                out["pronoun"][w] = row["gender"]
    return out


def words(text: str) -> list[str]:
    return [w for w in _SPLIT.split(_PLACEHOLDER.sub(" ", text).lower()) if w]


def decide(f: int, m: int) -> bool | None:
    if f and not m:
        return True
    if m and not f:
        return False
    if f and m and max(f, m) >= 3 * min(f, m):
        return f > m
    return None


def hints(text: str, found: list[tuple[str, str, int, int]], slots: dict[str, dict],
          context: tuple[str, ...] = ()) -> dict[str, bool]:
    """entity -> female, for the person entities the text gives a clear sex."""
    c = cues()
    people: list[str] = []
    votes: dict[str, list[int]] = {}
    for tok, label, st, en in found:
        if label != "PERSON":
            continue
        e = slots[tok]["entity"]
        if e not in people:
            people.append(e)
        before = words(text[max(0, st - 30):st])
        after = words(text[en:en + 30])
        for w, side in ((before[-1] if before else "", "before"), (after[0] if after else "", "after")):
            g = c[side].get(w)
            if g:
                v = votes.setdefault(e, [0, 0])
                v[0 if g == "f" else 1] += 1
    out: dict[str, bool] = {}
    for e, (f, m) in votes.items():
        d = decide(f, m)
        if d is not None:
            out[e] = d
    if len(people) == 1 and people[0] not in out:
        f = m = 0
        for t in (text, *context):
            for w in words(t):
                g = c["pronoun"].get(w)
                if g == "f":
                    f += 1
                elif g == "m":
                    m += 1
        d = decide(f, m)
        if d is not None:
            out[people[0]] = d
    return out
