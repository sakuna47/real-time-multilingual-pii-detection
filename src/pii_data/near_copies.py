"""Find prompts in train that are almost the same as a prompt in validate or test, and drop them from train.

    python -m src.pii_data.near_copies data/splits/sri_lankan            # report only
    python -m src.pii_data.near_copies data/splits/sri_lankan --drop     # rewrite train.jsonl, manifest, near_copies.json

The splits keep all versions of one source prompt together (group), but the sources hold different prompts with almost the
same wording: a user who edits a story and sends it again, a form that comes back with other values. A model could then
be tested on a text it has nearly seen. Prompts are compared in their source form (before translation), because two
near copies can be in different languages here. Personal values are left out, so only the wording counts.

Similarity = shared pieces of five words / pieces of the shorter prompt. A piece that occurs in more than 60 prompts is a
common template line and does not start a match. Validate and test are never changed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..common.paths import sources_dir
from .manifest import write_manifest
from .record import iter_jsonl

THRESHOLD = 0.5
COMMON = 60
SOURCES = ("nemotron_pii/train.jsonl", "nemotron_pii/test.jsonl", "wildchat/prompts.jsonl", "wildchat/native.jsonl",
           "aya/si.jsonl", "aya/ta.jsonl", "ai4privacy/en.jsonl")


def key(rec: dict) -> str:
    return rec["origin"].get("parent_id") or rec["group"]


def pieces(rec: dict, size: int = 5) -> frozenset:
    out, pos = [], 0
    for s in rec.get("spans", []):
        out.append(rec["text"][pos:s["start"]])
        pos = s["end"]
    words = re.findall(r"\w+", " X ".join([*out, rec["text"][pos:]]).lower())
    return frozenset(" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1)))


def near_copies(held_out: dict[str, frozenset], train: dict[str, frozenset], threshold: float = THRESHOLD) -> dict[str, tuple]:
    """{train id: (similarity, held-out id)} for the closest held-out prompt at or above the threshold."""
    seen = Counter(p for d in (held_out, train) for ps in d.values() for p in ps)
    where = defaultdict(list)
    for i, ps in held_out.items():
        for p in ps:
            if seen[p] <= COMMON:
                where[p].append(i)
    out = {}
    for j, ps in train.items():
        close = {i for p in ps for i in where.get(p, ())}
        best = max(((len(ps & held_out[i]) / max(1, min(len(ps), len(held_out[i]))), i) for i in close), default=(0, ""))
        if best[0] >= threshold:
            out[j] = (round(best[0], 3), best[1])
    return out


def run(folder: Path, drop: bool = False, sources: Path | None = None) -> dict:
    sources = sources or sources_dir()
    splits = {s: list(iter_jsonl(folder / f"{s}.jsonl")) for s in ("train", "dev", "test")}
    need, text = {key(r) for v in splits.values() for r in v}, {}
    for f in SOURCES:
        if (sources / f).exists():
            text.update((r["id"], pieces(r)) for r in iter_jsonl(sources / f) if r["id"] in need)
    parts = {s: {key(r): text[key(r)] for r in v if key(r) in text} for s, v in splits.items()}
    found = near_copies({**parts["dev"], **parts["test"]}, parts["train"])
    gone = [r for r in splits["train"] if key(r) in found]
    report = {"threshold": THRESHOLD, "train_records": len(splits["train"]), "near_copies_in_train": len(gone), "dropped": drop,
              "by_source": dict(Counter(r["id"].split(":")[0] for r in gone)),
              "records_without_source_text": sum(key(r) not in text for v in splits.values() for r in v)}
    if drop and gone:
        ids = {r["id"] for r in gone}
        with open(folder / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in splits["train"] if r["id"] not in ids)
        config = json.loads((folder / "manifest.json").read_text(encoding="utf-8")).get("config") or {}
        write_manifest(folder, dataset=f"splits/{folder.name}", config={**config, "near_copies_dropped": len(gone)})
        (folder / "near_copies.json").write_text(json.dumps(
            {**report, "records": {r["id"]: found[key(r)] for r in gone}}, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--drop", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(run(args.folder, args.drop), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
