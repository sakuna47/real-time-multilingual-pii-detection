"""Character spans <-> XLM-R token labels.

Storage keeps character spans only (DATA_FORMAT.md), so tokenising happens here, at training time.

- BIO labels on **every** subword, not just the first of a word: Sinhala and Tamil endings are written onto
  values ("0771234567ට", "Kamalge"), so a span can end in the middle of a word.
- Long texts become overlapping windows; at prediction time each token is read from the window where it
  has the most context on both sides.
- `roundtrip` measures how many gold spans survive spans -> tokens -> spans. That is the best score any
  model can reach with this tokenizer:

    python -m src.ner.data data/splits/sri_lankan/train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from ..pii_data.record import XLMR_LABELS, iter_jsonl, training_label

BASE_MODEL = "FacebookAI/xlm-roberta-base"
LABELS = ["O"] + [f"{p}-{k}" for k in XLMR_LABELS for p in ("B", "I")]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}
IGNORE = -100                       # special tokens and padding
MAX_LEN, STRIDE = 384, 96           # tokens per window, tokens shared by neighbouring windows


def gold_spans(rec: dict) -> list[tuple[int, int, str]]:
    """(start, end, type) for the 12 XLM-R types; regex-only types are O."""
    return [(s["start"], s["end"], k) for s in rec["spans"] if (k := training_label(s, "xlmr"))]


def load(path: str | Path, fraction: float = 1.0, limit: int | None = None) -> list[dict]:
    """Records of a split file. `fraction` keeps a fixed, nested share of the groups (learning curve: the
    25% set is inside the 50% set); `limit` keeps the N records with the lowest hash (quick tests)."""
    recs = list(iter_jsonl(path))
    if fraction < 1:
        recs = [r for r in recs if _hash(r["group"]) < fraction]
    return sorted(recs, key=lambda r: _hash(r["id"]))[:limit] if limit else recs


def _hash(s: str) -> float:
    return int(hashlib.sha256(f"curve:{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """XLM-R tokens may carry the space before a word."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


OPEN, CLOSE = "([{<", ")]}>"
EDGE_LEFT, EDGE_RIGHT = OPEN + "\"'`*|,;:", CLOSE + "\"'`*|.,;:!?\\"


def trim_punctuation(text: str, start: int, end: int, label: str) -> tuple[int, int]:
    """XLM-R joins digits and punctuation into one token ("3." or "2)"), so a predicted span can carry the
    sentence's punctuation. Brackets that are closed inside the span stay; passwords are left alone."""
    if label == "PASSWORD":
        return start, end
    while end - start > 1:
        a, b, piece = text[start], text[end - 1], text[start:end]
        if b in EDGE_RIGHT or b.isspace():
            if b in CLOSE and OPEN[CLOSE.index(b)] in piece:
                break
            end -= 1
        elif a in EDGE_LEFT or a.isspace():
            if a in OPEN and CLOSE[OPEN.index(a)] in piece:
                break
            start += 1
        else:
            break
    return start, end


def token_labels(text: str, offsets: list[tuple[int, int]], spans: list[tuple[int, int, str]]) -> list[int]:
    """BIO id per token. A token belongs to the span that covers more than half of its letters and digits (of
    all its characters if it has none), so "3." at the end of a phone number still counts as the phone."""
    out, prev = [], None
    for a, b in offsets:
        a, b = _trim(text, a, b)
        hit = None
        if a < b:
            near = [i for i, (s, e, _) in enumerate(spans) if s < b and a < e]
            if near:
                chars = [c for c in range(a, b) if text[c].isalnum()] or range(a, b)
                hit = next((i for i in near if 2 * sum(spans[i][0] <= c < spans[i][1] for c in chars) > len(chars)), None)
        elif prev is not None and spans[prev][0] < a < spans[prev][1]:
            hit = prev                      # a lone space token inside a span continues it
        out.append(LABEL2ID["O"] if hit is None else
                   LABEL2ID[("I-" if hit == prev else "B-") + spans[hit][2]])
        prev = hit
    return out


def encode(tokenizer, texts: list[str], max_len: int = MAX_LEN, stride: int = STRIDE) -> list[dict]:
    """One item per window: record index, input_ids, offsets ((-1, -1) for special tokens)."""
    enc = tokenizer(texts, truncation=True, max_length=max_len, stride=stride, return_overflowing_tokens=True,
                    return_offsets_mapping=True, return_special_tokens_mask=True)
    return [{"rec": enc["overflow_to_sample_mapping"][i], "input_ids": enc["input_ids"][i],
             "offsets": [(-1, -1) if sp else (int(o[0]), int(o[1]))
                         for o, sp in zip(enc["offset_mapping"][i], enc["special_tokens_mask"][i])]}
            for i in range(len(enc["input_ids"]))]


def features(tokenizer, records: list[dict], max_len: int = MAX_LEN, stride: int = STRIDE) -> list[dict]:
    """Training windows: encode() items plus `labels`."""
    wins = encode(tokenizer, [r["text"] for r in records], max_len, stride)
    spans = [gold_spans(r) for r in records]
    for w in wins:
        text = records[w["rec"]]["text"]
        real = [i for i, o in enumerate(w["offsets"]) if o[0] >= 0]
        labels = token_labels(text, [w["offsets"][i] for i in real], spans[w["rec"]])
        w["labels"] = [IGNORE] * len(w["offsets"])
        for i, y in zip(real, labels):
            w["labels"][i] = y
        # a window can start inside a span: its first token continues the span, it does not begin it
        if real and labels[0] and not LABELS[labels[0]].startswith("I-"):
            a = _trim(text, *w["offsets"][real[0]])[0]
            if any(s < a < e for s, e, _ in spans[w["rec"]]):
                w["labels"][real[0]] = labels[0] + 1            # B-X -> I-X
    return wins


def merge_windows(windows: list[tuple[list[tuple[int, int]], list]]) -> list[tuple[tuple[int, int], object]]:
    """[(offsets, value per token)] of one text -> one (offset, value) per token, in text order, each read
    from the window where the token is farthest from a window edge."""
    best: dict[tuple[int, int], tuple[int, object]] = {}
    for offsets, values in windows:
        n = len(offsets)
        for i, (o, v) in enumerate(zip(offsets, values)):
            if o[0] < 0:
                continue
            room = min(i, n - 1 - i)
            if o not in best or room > best[o][0]:
                best[o] = (room, v)
    return [(o, best[o][1]) for o in sorted(best)]


def decode(text: str, tokens: list[tuple[tuple[int, int], tuple[int, float]]]) -> list[dict]:
    """(offset, (label id, probability)) per token -> spans {start, end, label, score}. An I- tag that does
    not continue the same type starts a new span. score = mean probability of the span's tokens."""
    spans: list[dict] = []
    cur = None
    for (a, b), (y, p) in tokens:
        a, b = _trim(text, a, b)
        tag = LABELS[y]
        if a >= b:                          # lone space token: never opens, closes or extends a span
            continue
        if tag == "O":
            cur = None
            continue
        kind = tag[2:]
        if cur is not None and tag[0] == "I" and cur["label"] == kind:
            cur["end"] = max(cur["end"], b)
            cur["p"].append(p)
        else:
            cur = {"start": a, "end": b, "label": kind, "p": [p]}
            spans.append(cur)
    out = []
    for s in spans:
        a, b = trim_punctuation(text, s["start"], s["end"], s["label"])
        out.append({"start": a, "end": b, "label": s["label"], "score": round(sum(s["p"]) / len(s["p"]), 4)})
    return out


def roundtrip(tokenizer, records: list[dict], max_len: int = MAX_LEN, stride: int = STRIDE) -> dict:
    """Gold spans -> token labels -> spans: which gold spans cannot be represented exactly?"""
    by_rec: dict[int, list] = {}
    lengths = Counter()
    for w in features(tokenizer, records, max_len, stride):
        by_rec.setdefault(w["rec"], []).append((w["offsets"], [(max(y, 0), 1.0) for y in w["labels"]]))
        lengths[w["rec"]] += 1
    ok, bad, examples = Counter(), Counter(), []
    for i, r in enumerate(records):
        got = {(s["start"], s["end"], s["label"]) for s in decode(r["text"], merge_windows(by_rec[i]))}
        for s, e, k in gold_spans(r):
            if (s, e, k) in got:
                ok[k] += 1
            else:
                bad[k] += 1
                examples.append((r["id"], k, r["text"][max(0, s - 10):s] + "[[" + r["text"][s:e] + "]]" + r["text"][e:e + 10]))
    n = sum(ok.values()) + sum(bad.values())
    return {"records": len(records), "windows": sum(lengths.values()),
            "records_with_several_windows": sum(v > 1 for v in lengths.values()), "gold_spans": n,
            "recall_ceiling": round(sum(ok.values()) / n, 4) if n else None,
            "lost_by_type": dict(bad.most_common()), "examples": examples}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--examples", type=int, default=0)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    r = roundtrip(AutoTokenizer.from_pretrained(args.model), load(args.file, limit=args.limit), args.max_len)
    ex = r.pop("examples")
    print(json.dumps(r, indent=2, ensure_ascii=False))
    for e in ex[::max(1, len(ex) // args.examples)][:args.examples] if args.examples else []:
        print("  ", *e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
