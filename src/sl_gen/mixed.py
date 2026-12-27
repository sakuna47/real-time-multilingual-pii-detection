"""Mixed records: personal data and look-alike numbers in the same prompt (no LLM, nothing newly written).

    python -m src.sl_gen.mixed              # -> data/splits/sri_lankan_mixed/

In splits/sri_lankan a record held either PII or a look-alike number, never both (since 2026-12-27 a few look-alike
prompts also name a person; they are not used here), and every record without PII is short. XLM-R learned that style as a shortcut (src/ner/shortcut.py): it flagged 39% of the look-alikes that stood
after a PII record, but 0.3% of those in their own prompt. These records break the link between style and answer.
They are put together from texts of the same split and variety:

  lookalike_in_pii     a PII record + a look-alike clause
  pii_added            a PII record + a sentence with a real value from another PII record. Without it, "the number
                       that was added is harmless" would be the next shortcut
  pii_short            a prompt without PII + a sentence with a real value
  pii_with_lookalike   the same, + a look-alike clause
  long_without_pii     several prompts without PII + a look-alike clause
  plain                prompts with neither

Train clauses use the original and the accepted wordings (negative_wordings.csv); validate and test clauses use the
HELDOUT wordings only. The files in splits/sri_lankan are not changed, so older scores stay comparable:

  train.jsonl            train + mixed train records
  validate.jsonl         validate + mixed validate records, to choose the best epoch
  validate_mixed.jsonl   mixed validate records only, to score
  test_mixed.jsonl       mixed test records only. Score it once, after the test split is frozen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import git_commit, utc_now
from ..pii_data.manifest import write_manifest
from ..pii_data.record import SCHEMA_VERSION, detect_scripts, iter_jsonl, validate_record
from .negatives import CLAUSES, CLAUSES_TA_MIX, CLAUSES_V2, HELDOUT, KIND_TO_SPEC, value_for
from .varieties import get as get_variety
from .wordings import accepted

SIZES = {
    "train": {"lookalike_in_pii": 2700, "pii_added": 900, "pii_short": 900, "pii_with_lookalike": 900,
              "long_without_pii": 500, "plain": 500},
    "validate": {"lookalike_in_pii": 420, "pii_added": 180, "pii_short": 180, "pii_with_lookalike": 180,
                 "long_without_pii": 140, "plain": 100},
}
SIZES["test"] = SIZES["validate"]
SPLIT_FILE = {"train": "train", "validate": "dev", "test": "test"}     # file name and `split` value in splits/sri_lankan
SENTENCE_END = re.compile(r"[.?!\n]+\s+|\n")
LONGEST_SENTENCE = 200

# A piece of text with its annotations: (text, spans, distractors), offsets relative to the piece
Piece = tuple[str, list[dict], list[dict]]


def cut(text: str, spans: list[dict], a: int, b: int) -> Piece:
    """text[a:b] with the spans inside it; no span may cross an edge."""
    return text[a:b], [{**s, "start": s["start"] - a, "end": s["end"] - a} for s in spans if a <= s["start"] < b], []


def join(*pieces: Piece | str) -> Piece:
    text, spans, distractors = "", [], []
    for p in pieces:
        t, ss, ds = (p, [], []) if isinstance(p, str) else p
        n = len(text)
        spans += [{**s, "start": s["start"] + n, "end": s["end"] + n} for s in ss]
        distractors += [{**d, "start": d["start"] + n, "end": d["end"] + n} for d in ds]
        text += t
    return text, spans, distractors


def variety(rec: dict) -> str:
    return (rec.get("ext") or {}).get("variety") or rec["language"]["primary"]


def prompt_of(neg: dict) -> str:
    """The real prompt of a hard negative, without its look-alike clause."""
    at = neg["distractors"][0]["start"]
    return neg["text"][:max((m.end() for m in SENTENCE_END.finditer(neg["text"], 0, at)), default=0)].rstrip()


def sentences(rec: dict) -> list[Piece]:
    """Sentences that hold a number a look-alike can be confused with (phone, NIC, bank account) and some words."""
    out, text, a = [], rec["text"], 0
    for b in [m.end() for m in SENTENCE_END.finditer(text)] + [len(text)]:
        end = a + len(text[a:b].rstrip())
        inside = [s for s in rec["spans"] if s["start"] < end and a < s["end"]]
        whole = all(a <= s["start"] and s["end"] <= end for s in inside)
        number = any(s["label"] in ("PHONE", "BANK_ACCOUNT") or (s.get("subtype") or "").startswith("NIC_") for s in inside)
        if whole and number and end - a <= LONGEST_SENTENCE:
            words = sum(c.isalpha() for i, c in enumerate(text[a:end], a)
                        if not any(s["start"] <= i < s["end"] for s in inside))
            if words >= 8:
                out.append(cut(text, inside, a, end))
        a = b
    return out


def clause(kind: str, var: str, split: str, rng: random.Random, extra: dict) -> tuple[Piece, str]:
    """(look-alike clause, name of its wording)"""
    if split == "train":
        original = next(t[kind][var] for t in (CLAUSES, CLAUSES_V2, CLAUSES_TA_MIX) if var in t.get(kind, {}))
        name, wording = rng.choice([("original", original), *((w["id"], w["text"]) for w in extra.get((kind, var), []))])
    else:
        name, wording = "heldout", HELDOUT[kind][var]
    value, (pre, suf) = value_for(kind, rng), wording.split("{X}")
    return (pre + value + suf, [], [{"start": len(pre), "end": len(pre) + len(value), "kind": KIND_TO_SPEC[kind]}]), name


def after(first: str) -> str:
    return " " if first.rstrip().endswith((".", "?", "!", "।")) else ". "


def place(host: dict, added: Piece, rng: random.Random) -> tuple[Piece, str]:
    """`added` at the start, at a line break in the middle, or at the end (new line or same line) of a record"""
    text = host["text"].rstrip()
    where = rng.choices(["end_newline", "end_same_line", "middle", "start"], [40, 20, 25, 15])[0]
    if where == "middle":
        breaks = [m.start() for m in re.finditer("\n", text)
                  if text[:m.start()].strip() and not any(s["start"] <= m.start() < s["end"] for s in host["spans"])]
        if breaks:
            i = rng.choice(breaks)
            return join(cut(text, host["spans"], 0, i), "\n", added, cut(text, host["spans"], i, len(text))), where
        where = "end_newline"
    whole = cut(text, host["spans"], 0, len(text))
    if where == "start":
        return join(added, "\n", whole), where
    return join(whole, "\n" if where == "end_newline" else after(text), added), where


def build(records: list[dict], split: str, sizes: dict[str, int], seed: int = 42) -> list[dict]:
    """Mixed records from the records of one split."""
    if wrong := {r["split"] for r in records} - {SPLIT_FILE[split]}:
        raise ValueError(f"records of another split: {wrong}")
    rng, extra = random.Random(f"mixed:{split}:{seed}"), accepted() if split == "train" else {}
    hosts, prompts, sents = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in sorted(records, key=lambda r: hashlib.sha256(f"mixed:{r['id']}".encode()).hexdigest()):
        if r["spans"] and r["distractors"]:
            continue                       # a look-alike prompt that also names a person: already mixed
        if r["spans"]:
            hosts[variety(r)].append(r)
            sents[variety(r)] += [(r, p) for p in sentences(r)[:2]]
        elif "hard_negative" in r["tags"]:
            prompts[variety(r)].append(r)
    varieties = sorted(v for v in hosts if prompts[v] and sents[v])
    kinds, turn = sorted(HELDOUT), Counter()

    def take(pool: dict, v: str, name: str):
        """Next item of a pool; every item is used once before any is used again."""
        turn[name, v] += 1
        return pool[v][(turn[name, v] - 1) % len(pool[v])]

    out, texts = [], {r["text"] for r in records}
    for mix, n in sizes.items():
        for i in range(n):
            v, kind = varieties[i % len(varieties)], kinds[i // len(varieties) % len(kinds)]
            used, info = [], {}
            if mix in ("lookalike_in_pii", "pii_added"):
                host = take(hosts, v, "host")
                if mix == "pii_added":
                    source, added = take(sents, v, "sentence")
                    if source["id"] == host["id"]:
                        source, added = take(sents, v, "sentence")
                    used = [host, source]
                else:
                    added, info["wording"] = clause(kind, v, split, rng, extra)
                    used, info["distractor_kind"] = [host], kind
                piece, info["place"] = place(host, added, rng)
            else:
                count = {"long_without_pii": rng.randint(3, 7), "plain": rng.randint(1, 5)}.get(mix, 1)
                used = [take(prompts, v, "prompt") for _ in range(count)]
                piece = join(prompt_of(used[0]))
                for r in used[1:]:
                    piece = join(piece, rng.choice(["\n", after(piece[0])]), prompt_of(r))
                parts = []
                if mix.startswith("pii"):
                    source, sentence = take(sents, v, "sentence")
                    used.append(source)
                    parts.append(sentence)
                if mix in ("pii_with_lookalike", "long_without_pii"):
                    look, info["wording"] = clause(kind, v, split, rng, extra)
                    info["distractor_kind"] = kind
                    parts.append(look)
                rng.shuffle(parts)
                for p in parts:
                    piece = join(piece, rng.choice(["\n", after(piece[0])]), p)
            rec = _record(mix, i, split, v, piece, used, info)
            value = [rec["text"][d["start"]:d["end"]] for d in rec["distractors"]]
            if rec["text"] in texts or any(rec["text"].count(x) > 1 for x in value):
                continue
            if errors := validate_record(rec):
                raise ValueError(f"{rec['id']}: {errors}")
            texts.add(rec["text"])
            out.append(rec)
    return out


def _record(mix: str, i: int, split: str, v: str, piece: Piece, used: list[dict], info: dict) -> dict:
    text, spans, distractors = piece
    first, var, scripts = used[0], get_variety(v), set(detect_scripts(text))
    return {
        "schema_version": SCHEMA_VERSION, "id": f"mix:{var.lang}:{split}-{mix}-{i}-{v}", "text": text, "spans": spans,
        "label_set": "v2" if any(r["label_set"] == "v2" for r in used) else "v1",
        "language": var.language_block(has_latin="Latn" in scripts, has_native=var.native_script in scripts),
        "domain": first["domain"], "region": "LK",
        "origin": {"method": "template_filled", "dataset": first["origin"].get("dataset"),
                   "source_id": first["origin"].get("source_id"), "parent_id": first["id"], "template_id": f"mix:{mix}",
                   "license": " + ".join(sorted({r["origin"].get("license") or "unknown" for r in used}))},
        "generation": {"pipeline": "src.sl_gen.mixed", "pipeline_version": "1.0", "git_commit": git_commit(),
                       "seed": None, "created_at": utc_now(), "models": []},
        "validation": {"status": "auto_passed", "checks": {"schema": True, "distractor_offsets": True}},
        "implicit": None, "distractors": distractors, "split": SPLIT_FILE[split], "group": first["group"],
        "tags": ["mixed"], "ext": {"variety": v, "mix": mix, "mixed_from": [r["id"] for r in used], **info},
    }


def _write(path: Path, recs: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run(seed: int = 42) -> dict:
    src, out = data_root() / "splits" / "sri_lankan", data_root() / "splits" / "sri_lankan_mixed"
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, sizes in SIZES.items():
        base = list(iter_jsonl(src / f"{SPLIT_FILE[split]}.jsonl"))
        mixed = build(base, split, sizes, seed)
        if split != "test":
            _write(out / f"{split}.jsonl", base + mixed)
        if split != "train":
            _write(out / f"{split}_mixed.jsonl", mixed)
        stats[split] = {"original": len(base), "mixed": len(mixed), **Counter(r["ext"]["mix"] for r in mixed)}
    write_manifest(out, dataset="sri_lankan_mixed", config={"seed": seed, "sizes": SIZES})
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    print(json.dumps(run(ap.parse_args().seed), indent=2))
    sys.exit(0)
