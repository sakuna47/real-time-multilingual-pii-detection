"""Add the reviewed missing names to the records and fail the prompts that still hold a placeholder.

    python -m src.validate.names_apply --dry-run     # counts only
    python -m src.validate.names_apply               # writes data/validated/sri_lankan

Input: data/review/names/final.json, one {"split", "id", "start", "end", "value"} per name (find_names.py -> review).
A name becomes a PERSON span with source_labels ["found_name"], so it can always be told apart from the first labels.
A prompt with a leftover placeholder (LASTNAME1_B, { PERSON_1}) gets the status auto_failed: nothing is deleted, and
the splits leave it out. Everything is checked before the first file is written. Running it twice changes nothing more.
Afterwards rebuild the splits (src.pii_data.split) and the mixed prompts (src.sl_gen.mixed).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..common.paths import data_root
from ..pii_data.record import detect_scripts, iter_jsonl, validate_record
from .checks import has_leftover

MARK = "found_name"


def add_names(rec: dict, names: list[dict]) -> int:
    """Add the names to one record. Returns how many were new; a name that does not fit is an error."""
    new = 0
    for n in names:
        s, e = n["start"], n["end"]
        if rec["text"][s:e] != n["value"]:
            raise ValueError(f"{rec['id']}: the text at {s}-{e} is not the reviewed name")
        hit = [x for x in rec["spans"] if x["start"] < e and s < x["end"]]
        if any((x["start"], x["end"], x["label"]) == (s, e, "PERSON") for x in hit):
            continue
        if hit:
            raise ValueError(f"{rec['id']}: the name at {s}-{e} overlaps a {hit[0]['label']} label")
        rec["spans"].append({"start": s, "end": e, "label": "PERSON", "subtype": None, "value": n["value"],
                             "source_labels": [MARK], "script": (detect_scripts(n["value"]) or [None])[0]})
        new += 1
    rec["spans"].sort(key=lambda x: x["start"])
    return new


def run(folder: Path, names: list[dict], dry_run: bool = False) -> dict:
    by_id = defaultdict(list)
    for n in names:
        by_id[n["id"]].append(n)
    stats, files, found = Counter(), {}, set()
    for path in sorted(folder.rglob("*.jsonl")):
        if path.name.endswith("rejected.jsonl"):
            continue
        rows, changed = list(iter_jsonl(path)), False
        for r in rows:
            if r["id"] in by_id:
                found.add(r["id"])
                n = add_names(r, by_id[r["id"]])
                stats["names_added"] += n
                stats["prompts_with_new_names"] += bool(n)
                changed |= bool(n)
            if has_leftover(r["text"]) and r["validation"]["status"] != "auto_failed":
                r["validation"]["status"] = "auto_failed"
                r["validation"].setdefault("checks", {})["no_placeholders"] = False
                stats["prompts_failed_leftover_placeholder"] += 1
                changed = True
            if changed and (errors := validate_record(r)):
                raise ValueError(f"{r['id']}: {errors}")
        if changed:
            files[path] = rows
    if missing := set(by_id) - found:
        raise ValueError(f"{len(missing)} reviewed ids are not in {folder}, for example {sorted(missing)[0]}")
    if not dry_run:
        for path, rows in files.items():
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
            tmp.replace(path)
    return {**stats, "files_changed": len(files), "dry_run": dry_run}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    names = json.loads((data_root() / "review" / "names" / "final.json").read_text(encoding="utf-8"))
    print(json.dumps(run(data_root() / "validated" / "sri_lankan", names, args.dry_run), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
