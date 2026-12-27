"""Find names of people that the dataset forgot to label.

    python -m src.validate.find_names --dry-run                     # no model, prints the size and the highest cost
    python -m src.validate.find_names --splits validate --limit 60  # small paid trial: read "known names found" first
    python -m src.validate.find_names                               # everything; answers are cached, so a rerun is free

The rule (docs/DATA_FORMAT.md section 3): every name of a person is PERSON, also famous and fictional people.

An LLM that is not our detector lists ALL names in each prompt. Our own model must not do this: in the test split it
would mark its own exam, and in train it has already learned the gaps. Because the LLM also lists the names we
know, the share of known names it finds tells us how far to trust it. This script changes no record: it writes
candidates to data/review/names/<split>.jsonl, and a person decides.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from ..common.paths import data_root, logs_dir
from ..llm import get_llm
from ..llm.config import load_config
from ..llm.cost import deepseek_balance, load_pricing, remaining_for
from ..llm.mock import MockClient
from ..pii_data.record import iter_jsonl
from ..translate.steps import _batched

ROLE, PROMPT = "name_finder", "find_names_v1"
FILES = {"train": "train.jsonl", "validate": "dev.jsonl", "test": "test.jsonl"}
# Nemotron prompts are documents whose people were all placeholders: few gaps, 78% of the characters
SKIP = "Nemotron"
TOKENS_PER_CHAR = 1.0     # above every average measured on our own calls, so the cost is an upper limit
PROMPT_TOKENS = 500       # instructions, sent with every request
VIRAMA = "\u0bcd\u0dca"   # Tamil and Sinhala sign for "no vowel"
MAX_ENDING = 6            # letters a Sinhala/Tamil ending may add after a name


def dataset(r: dict) -> str:
    return (r["origin"].get("dataset") or "").split("/")[-1]


def check(text: str, out: Any) -> tuple[Any, str | None]:
    if not isinstance(out, list) or not all(isinstance(n, str) for n in out):
        return None, "names: not a list of strings"
    return [n for n in dict.fromkeys(unicodedata.normalize("NFC", n).strip() for n in out) if n], None


def is_letter(c: str) -> bool:
    return unicodedata.category(c)[0] in "LM" or c in "\u200c\u200d"


def locate(text: str, name: str) -> list[tuple[int, int, bool]]:
    """(start, end, exact) of each place the name is written. exact is False when an ending is joined to it."""
    native, out = any(0x0B80 <= ord(c) <= 0x0DFF for c in name), []
    stem = name[:-1] if name[-1] in VIRAMA and len(name) > 3 else name     # an ending replaces the last sign
    at = text.find(stem)
    while at >= 0:
        s = at
        e = s + len(stem)
        while e < len(text) and (unicodedata.category(text[e])[0] == "M" or text[e] in "\u200c\u200d"):
            e += 1                                                  # never cut a letter from its vowel sign
        rest = 0
        while e + rest < len(text) and is_letter(text[e + rest]):
            rest += 1
        starts_word = s == 0 or not (is_letter(text[s - 1]) or text[s - 1].isdigit() or text[s - 1] in "@_")
        clean_end = rest == 0 and text[s:e] == name and text[e:e + 1] not in ("@", "_")
        # an English-letter name must be the whole word; a very short native name too
        if starts_word and (clean_end or (native and rest <= MAX_ENDING and len(name) >= 3)):
            out.append((s, e, clean_end))
        at = text.find(stem, s + 1)
    return out


def missing(r: dict, names: list[str]) -> tuple[list[dict], Counter]:
    """Names found by the LLM that no label covers. The longest name wins where two overlap."""
    taken = [(s["start"], s["end"]) for s in r["spans"]] + [(d["start"], d["end"]) for d in r.get("distractors") or []]
    out, stats = [], Counter()
    for name in sorted(names, key=len, reverse=True):
        places = locate(r["text"], name)
        stats["names not in the text"] += not places
        for s, e, exact in places:
            if any(s < b and a < e for a, b in taken):
                stats["already labelled"] += 1
                continue
            taken.append((s, e))
            out.append({"id": r["id"], "variety": r["ext"]["variety"], "dataset": dataset(r), "start": s, "end": e,
                        "value": r["text"][s:e], "exact": exact})
    return sorted(out, key=lambda c: c["start"]), stats


def known_found(r: dict, names: list[str]) -> tuple[int, int]:
    """(known PERSON values the LLM also found, all known PERSON values)."""
    places = [p for n in names for p in locate(r["text"], n)]
    known = [s for s in r["spans"] if s["label"] == "PERSON"]
    return sum(any(a < s["end"] and s["start"] < b for a, b, _ in places) for s in known), len(known)


def highest_cost(records: list[dict], batch: int, price: dict) -> float:
    """Every request once at list price, plus 10% for repeats. Output: 60 tokens per prompt."""
    tokens_in = sum(len(r["text"]) for r in records) * TOKENS_PER_CHAR + PROMPT_TOKENS * (len(records) / batch + 1)
    return 1.1 * (tokens_in * price["input"] + 60 * len(records) * price["output"]) / 1e6


def run(splits: list[str], *, limit: int | None, dry_run: bool, batch: int = 4, workers: int = 16, chunk: int = 400,
        min_budget: float = 0.5, folder: Path | None = None, out_dir: Path | None = None, client=None) -> dict:
    folder = folder or data_root() / "splits" / "sri_lankan"
    out_dir = out_dir or data_root() / "review" / ("names_dryrun" if dry_run else "names")
    work = {}
    for s in splits:
        rows = [r for r in iter_jsonl(folder / FILES[s]) if SKIP not in dataset(r)]
        rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())   # mixed, so --limit is a fair sample
        work[s] = rows[:limit]
    cfg = load_config()
    model = cfg.role(ROLE).model
    cost = highest_cost([r for v in work.values() for r in v], batch, load_pricing()[0][model])
    paid = not dry_run and client is None
    # DeepSeek tells its real balance; our own log missed spending once (2026-12-27: log $2.29, real $0.00)
    left = deepseek_balance() if paid and model.startswith("deepseek:") else \
        remaining_for(logs_dir() / "llm_calls.jsonl", {model.split(":")[0]})
    print(f"{ {s: len(v) for s, v in work.items()} } prompts, {model}, highest cost ${cost:.2f}, balance about ${left}", flush=True)
    if paid and (left is None or left - cost < min_budget):
        raise SystemExit(f"stopped: this could leave less than ${min_budget}")
    if dry_run:
        client = MockClient(handler=lambda req: json.dumps({"items": [[]] * req.messages[-1].content.count('\n "')}))
    llm = get_llm(ROLE, config=cfg, dry_run=dry_run, provider_client=client, run_id="find-names", use_cache=client is None)
    report: dict = {"model": model, "prompt": PROMPT, "dry_run": dry_run, "highest_cost_usd": round(cost, 3), "splits": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, rows in work.items():
        cands, stats, hit, known, failed = [], Counter(), 0, 0, []
        for i in range(0, len(rows), chunk):
            part = rows[i:i + chunk]
            for r, (names, err) in zip(part, _batched(llm, PROMPT, [r["text"] for r in part], "items", check, vars={},
                                                      batch_size=batch, workers=workers)):
                if err:
                    failed.append(r["id"])
                    continue
                c, st = missing(r, names)
                cands += c
                stats += st
                a, b = known_found(r, names)
                hit, known = hit + a, known + b
            print(f"  {s}: {min(i + chunk, len(rows))}/{len(rows)}, {len(cands)} missing names", flush=True)
        with open(out_dir / f"{s}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
        report["splits"][s] = {"prompts": len(rows), "failed": failed, "missing_names": len(cands),
                               "prompts_with_missing_names": len({c["id"] for c in cands}),
                               "by_dataset": dict(Counter(c["dataset"] for c in cands).most_common()),
                               "with_joined_ending": sum(not c["exact"] for c in cands), **stats,
                               "known_names_found": round(hit / known, 4) if known else None, "known_names": known}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", choices=list(FILES), default=list(FILES))
    ap.add_argument("--limit", type=int, help="prompts per split (for a trial)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(run(args.splits, limit=args.limit, dry_run=args.dry_run), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
