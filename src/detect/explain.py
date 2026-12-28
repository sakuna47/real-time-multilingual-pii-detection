"""Which words made XLM-R give a value its type? SHAP values, one per word.

    python -m src.detect.explain data/models/xlmr_b3 "mage nama Kamal, call 0774829163"

The model runs many times with some words hidden behind the mask token. A word's share is how much it changes the score of the
type on average, over random orders of hiding (shap.PermutationExplainer). Shares are on the score's own scale and add up:

    score with every word  =  score with nothing visible  +  sum of all shares

The value itself is one player and each word near it is one, so a result can be read as "the digits" against "the words around".
Only the nearest `NEAR` words are players; words a little further away stay visible, and the text is cut `KEEP` words from the value.

Only for answers in which XLM-R took part. A value found by a rule alone already has its full reason: the rule.
This takes seconds, so it runs when the user asks for it, never with the normal check. It shows what moved the model, not that the
answer is right.
"""

from __future__ import annotations

import contextlib
import re
import sys

from ..ner.data import LABEL2ID, encode
from .merge import type_of
from .regex_engine import Detection

EXPLAIN_VERSION = "1.0"
NEAR, KEEP = 10, 12            # words on both sides together that get a share; words kept on each side
ROUNDS = 3                     # random orders, each used forwards and backwards. Against 10: same picture, one word up to .1 off
BATCH = 16


def can_explain(d: Detection) -> bool:
    return d.layer != "L1"


def players(text: str, start: int, end: int, near: int = NEAR) -> list[tuple[int, int]]:
    """The value and the `near` words closest to it, in the order of the text. Signs without a letter or digit do not count."""
    words = [m.span() for m in re.finditer(r"\S+", text) if any(c.isalnum() for c in m.group())]
    outside = [(a, b) for a, b in words if b <= start or a >= end]
    outside.sort(key=lambda w: (start - w[1] if w[1] <= start else w[0] - end))
    return sorted([(start, end), *outside[:near]])


def crop(text: str, start: int, end: int, keep: int = KEEP) -> tuple[int, int]:
    """The part of the text with `keep` words on each side of the value."""
    before = [m.start() for m in re.finditer(r"\S+", text[:start])]
    after = [end + m.end() for m in re.finditer(r"\S+", text[end:])]
    return (before[-keep] if len(before) > keep else 0), (after[keep - 1] if len(after) > keep else len(text))


def hide(text: str, spans: list[tuple[int, int]], visible, mask: str, value: tuple[int, int]) -> tuple[str, int, int]:
    """The text with the spans that are not visible replaced by `mask`, and where the value stands now."""
    out, last, size, at = [], 0, 0, (0, 0)
    for (a, b), v in zip(spans, visible):
        piece = text[a:b] if v else mask
        out += [text[last:a], piece]
        size += a - last
        if (a, b) == value:
            at = size, size + len(piece)
        size += len(piece)
        last = b
    return "".join([*out, text[last:]]), *at


class Explainer:
    """`tagger` = src.ner.predict.Tagger. `lock` is held for one batch at a time, so a normal check can go in between."""

    def __init__(self, tagger, lock=None):
        self.tagger, self.lock = tagger, lock or contextlib.nullcontext()
        self.mask = tagger.tokenizer.mask_token

    def scores(self, items: list[tuple[str, int, int]], kind: str) -> list[float]:
        """The model's score of `kind` for the marked place in each text: P(B) + P(I), mean over its tokens."""
        from ..ner.predict import pad
        t = self.tagger
        torch, ids = t.torch, [LABEL2ID[f"B-{kind}"], LABEL2ID[f"I-{kind}"]]
        out = [0.0] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        for i in range(0, len(order), BATCH):
            part = order[i:i + BATCH]
            with self.lock:
                wins = encode(t.tokenizer, [items[j][0] for j in part], t.max_len, t.stride)
            first = {}
            for w in wins:                                   # a cropped text nearly always fits one window; else the best one
                text, a, b = items[part[w["rec"]]]
                places = [n for n, (x, y) in enumerate(w["offsets"]) if x < b and a < y and text[x:y].strip()]
                if len(places) > len(first.get(w["rec"], (None, []))[1]):
                    first[w["rec"]] = (w, places)
            rows = list(first.items())
            if not rows:
                continue
            with self.lock, torch.inference_mode():
                x, m = pad([w["input_ids"] for _, (w, _) in rows], t.tokenizer.pad_token_id, torch)
                p = t.model(input_ids=x.to(t.device), attention_mask=m.to(t.device)).logits.float().softmax(-1)[:, :, ids].sum(-1).tolist()
            for (rec, (_, places)), row in zip(rows, p):
                out[part[rec]] = sum(row[n] for n in places) / len(places)
        return out

    def __call__(self, text: str, start: int, end: int, kind: str, rounds: int = ROUNDS, near: int = NEAR) -> dict:
        """{type, score, base, value_only, words_only, value, words: [{start, end, share}]}; offsets in `text`."""
        import numpy as np
        import shap
        left, right = crop(text, start, end)
        part, value = text[left:right], (start - left, end - left)
        spans = players(part, *value, near)
        known: dict[tuple, float] = {}

        def score(rows) -> "np.ndarray":
            keys = [tuple(bool(v) for v in r) for r in rows]
            new = list(dict.fromkeys(k for k in keys if k not in known))
            known.update(zip(new, self.scores([hide(part, spans, k, self.mask, value) for k in new], kind)))
            return np.array([known[k] for k in keys])

        n, me = len(spans), spans.index(value)
        full, nothing = (True,) * n, (False,) * n
        only, without = tuple(i == me for i in range(n)), tuple(i != me for i in range(n))
        score([full, nothing, only, without])
        if n == 1:
            shares = [known[full] - known[nothing]]
        else:
            explainer = shap.PermutationExplainer(score, np.zeros((1, n)), seed=0)
            shares = explainer(np.ones((1, n)), max_evals=rounds * (2 * n + 1), silent=True).values[0].tolist()
        return {"version": EXPLAIN_VERSION, "type": kind, "score": known[full], "base": known[nothing], "value_only": known[only],
                "words_only": known[without], "value": shares[me], "runs": len(known),
                "words": [{"start": a + left, "end": b + left, "share": s} for i, ((a, b), s) in enumerate(zip(spans, shares)) if i != me]}

    def detection(self, text: str, d: Detection, **kw) -> dict:
        return self(text, d.start, d.end, type_of(d), **kw)


def as_text(text: str, start: int, end: int, e: dict) -> str:
    rows = [(e["value"], text[start:end] + "  (the value)")] + [(w["share"], text[w["start"]:w["end"]]) for w in e["words"]]
    return "\n".join([f"{e['type']} {text[start:end]!r}: score {e['score']:.3f}, nothing visible {e['base']:.3f}, value alone {e['value_only']:.3f}, "
                      f"words alone {e['words_only']:.3f}, {e['runs']} runs", *(f"  {s:+.3f}  {w}" for s, w in sorted(rows, key=lambda r: -abs(r[0])))])


if __name__ == "__main__":
    import time

    from .merge import Detector
    message = " ".join(sys.argv[2:]) or sys.stdin.read()
    detector = Detector.load(sys.argv[1])
    explain = Explainer(detector.tagger)
    for found in detector(message):
        if can_explain(found):
            began = time.perf_counter()
            result = explain.detection(message, found)
            print(as_text(message, found.start, found.end, result), f"\n  {time.perf_counter() - began:.1f} s\n")
        else:
            print(f"{type_of(found)} {found.value!r}: found by a rule alone ({'; '.join(found.reasons)})\n")
