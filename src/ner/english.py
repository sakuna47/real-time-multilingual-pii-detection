"""English PII records for stage A (pre-training before the Sri Lankan data).

    python -m src.ner.english                     # AI4Privacy English -> data/splits/english_pii/
    python -m src.ner.english --nemotron 20000    # also add N Nemotron-PII records

Many Sri Lankan records are translations of these same English texts. Training on the English original of
a validate or test record would leak its content, so every source used by Sri Lankan validate/test is left
out here. Output: train.jsonl and validate.jsonl (5%, by group).

LICENCE: AI4Privacy is academic, non-commercial, no redistribution: keep the output private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..common.paths import data_root, sources_dir
from ..pii_data.manifest import write_manifest
from ..pii_data.record import from_ai4privacy_row, iter_jsonl

MAX_CHARS = 2500
VALIDATE_SHARE = 0.05


def family(group: str) -> str:
    """One key per source text: "ai4p:en:53431B" and "ai4p:53431A" are parts of document 53431."""
    m = re.fullmatch(r"ai4p:(?:en:)?(\d+)[A-Z]*", group)
    return f"ai4p:{m.group(1)}" if m else group


def held_out(splits: Path) -> set[str]:
    """Source families behind the Sri Lankan validate and test records."""
    out = {family(r["group"]) for s in ("dev", "test") for r in iter_jsonl(splits / f"{s}.jsonl")}
    if not out:
        raise SystemExit(f"no validate/test records in {splits}: cannot rule out leakage")
    return out


def _share(key: str) -> float:
    return int(hashlib.sha256(f"english:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def ai4privacy():
    from ..sources.ai4privacy import FILES, LICENSE, REPO_ID
    from ..sources.common import hf_file
    for name in FILES:
        for row in iter_jsonl(hf_file(REPO_ID, name)):
            if row.get("language") != "English":
                continue
            rec = from_ai4privacy_row(row)
            if rec:
                rec["origin"]["license"] = LICENSE
                rec["tags"] = ["license_ai4privacy"]
            yield rec


def nemotron(n: int):
    rows = [r for f in ("train", "test") for r in iter_jsonl(sources_dir("nemotron_pii") / f"{f}.jsonl")
            if "has_unmapped_pii" not in r["tags"] and r["spans"]]
    yield from sorted(rows, key=lambda r: _share(r["id"]))[:n]


def build(out: Path, splits: Path, n_nemotron: int = 0) -> dict:
    skip = held_out(splits)
    out.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    seen: set[str] = set()
    with open(out / "train.jsonl", "w", encoding="utf-8", newline="\n") as tr, \
            open(out / "validate.jsonl", "w", encoding="utf-8", newline="\n") as va:
        for source, rows in (("ai4privacy", ai4privacy()), ("nemotron", nemotron(n_nemotron) if n_nemotron else ())):
            for r in rows:
                key = family(r["group"]) if r else None
                why = ("bad_offsets" if r is None else "used_by_validate_or_test" if key in skip
                       else "too_long" if len(r["text"]) > MAX_CHARS else "duplicate" if r["text"] in seen else None)
                if why:
                    stats[f"{source}: skipped, {why}"] += 1
                    continue
                seen.add(r["text"])
                name = "validate" if _share(key) < VALIDATE_SHARE else "train"
                r["split"] = "dev" if name == "validate" else "train"       # spec 1.x name of the validate split
                (va if name == "validate" else tr).write(json.dumps(r, ensure_ascii=False) + "\n")
                stats[f"{source}: {name}"] += 1
    write_manifest(out, dataset="splits/english_pii", config={"nemotron": n_nemotron, "max_chars": MAX_CHARS,
                                                              "validate_share": VALIDATE_SHARE, "stats": dict(stats)})
    return dict(stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemotron", type=int, default=0, help="also add N English Nemotron-PII records")
    args = ap.parse_args(argv)
    root = data_root() / "splits"
    print(json.dumps(build(root / "english_pii", root / "sri_lankan", args.nemotron), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
