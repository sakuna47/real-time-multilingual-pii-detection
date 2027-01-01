"""Bring the reviewed labels from data/validated into the two test files, and freeze them.

    python -m src.validate.refresh_test             # shows what would change
    python -m src.validate.refresh_test --write     # changes test.jsonl and test_mixed.jsonl only
    python -m src.validate.refresh_test --freeze    # writes data/splits/test_freeze.json; --check compares with it
    python -m src.validate.refresh_test --freeze-english   # the same for splits/english_lk/test.jsonl

A new split run could move records or build other mixed prompts. This only replaces the labels of prompts that are already in test, so train
and validate stay exactly as the model saw them. A mixed test prompt repeats a sentence of a test prompt: when the type of that value
changed, it changes there too. Anything harder (a value added, removed or with new edges) that a mixed prompt uses stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import utc_now
from ..pii_data.manifest import write_manifest
from ..pii_data.record import iter_jsonl, validate_record

TEST, MIXED = Path("sri_lankan") / "test.jsonl", Path("sri_lankan_mixed") / "test_mixed.jsonl"
ENGLISH, ENGLISH_LOCK = Path("english_lk") / "test.jsonl", Path("english_lk") / "test_freeze.json"     # a set of its own: the first freeze stays as it is
KIND = ("label", "subtype")


def refresh(test: list[dict], mixed: list[dict], validated: dict[str, dict]) -> tuple[list[dict], list[dict], dict]:
    """(test, mixed, what changed). Rejected prompts leave test, and so do the mixed prompts made from them."""
    out, retyped, moved, gone = [], {}, set(), set()
    for old in test:
        new = validated[old["id"]]
        if new["text"] != old["text"]:
            raise ValueError(f"{old['id']}: the text changed, not only the labels")
        if (new.get("validation") or {}).get("status") == "human_rejected":
            gone.add(old["id"])
            continue
        before, after = ({(s["start"], s["end"]): s for s in r["spans"]} for r in (old, new))
        if set(before) != set(after):
            moved.add(old["id"])
        for place in set(before) & set(after):
            if any(before[place].get(k) != after[place].get(k) for k in KIND):
                retyped.setdefault(old["id"], []).append((before[place], after[place]))
        out.append({**new, "split": old["split"]})
    out_mixed, mixed_changed = [], []
    for m in mixed:
        parts = set(m["ext"]["mixed_from"])
        if parts & gone:
            mixed_changed.append(m["id"])
            continue
        if parts & moved:
            raise ValueError(f"{m['id']}: made from a prompt whose values changed; rebuild it by hand")
        m = json.loads(json.dumps(m))
        for part in parts & set(retyped):
            for before, after in retyped[part]:
                for s in m["spans"]:
                    if s["value"] == before["value"] and s["label"] == before["label"]:
                        s.update({k: after.get(k) for k in KIND})
                        mixed_changed.append(m["id"])
        out_mixed.append(m)
    for r in out + out_mixed:
        if errors := validate_record(r):
            raise ValueError(f"{r['id']}: {errors}")
    return out, out_mixed, {"test_labels_changed": sorted(moved | set(retyped)), "test_removed": sorted(gone), "mixed_changed": mixed_changed}


def digests(splits: Path) -> dict[str, str]:
    return {p.as_posix(): hashlib.sha256((splits / p).read_bytes()).hexdigest() for p in (TEST, MIXED)}


def require_frozen(split: str) -> None:
    """Scoring calls this: the test files may only be read when they are frozen and unchanged."""
    if not split.startswith("test"):
        return
    splits = data_root() / "splits"
    if split == "test_english":
        lock = splits / ENGLISH_LOCK
        if not lock.exists() or json.loads(lock.read_text(encoding="utf-8"))["sha256"] != hashlib.sha256((splits / ENGLISH).read_bytes()).hexdigest():
            raise SystemExit("test_english: the file is not frozen, or it changed since the freeze (src.validate.refresh_test --freeze-english)")
        return
    frozen = splits / "test_freeze.json"
    if not frozen.exists() or json.loads(frozen.read_text(encoding="utf-8"))["sha256"] != digests(splits):
        raise SystemExit(f"{split}: the test files are not frozen, or they changed since the freeze (src.validate.refresh_test)")


def _save(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--write", "--freeze", "--check", "--freeze-english"):
        ap.add_argument(flag, action="store_true")
    args, splits = ap.parse_args(argv), data_root() / "splits"
    frozen = splits / "test_freeze.json"
    if args.freeze_english:
        if (splits / ENGLISH_LOCK).exists():
            require_frozen("test_english")
        else:
            (splits / ENGLISH_LOCK).write_text(json.dumps({"date": utc_now(), "sha256": hashlib.sha256((splits / ENGLISH).read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
        print("the English test file is frozen")
        return 0
    if args.check:
        same = json.loads(frozen.read_text(encoding="utf-8"))["sha256"] == digests(splits)
        print("the test files are as frozen" if same else "THE TEST FILES CHANGED SINCE THE FREEZE")
        return 0 if same else 1
    if frozen.exists():
        raise SystemExit(f"{frozen} exists: the test files are frozen")
    test, mixed = list(iter_jsonl(splits / TEST)), list(iter_jsonl(splits / MIXED))
    validated = {r["id"]: r for p in (data_root() / "validated" / "sri_lankan").rglob("*.jsonl") if not p.name.endswith("rejected.jsonl") for r in iter_jsonl(p)}
    new_test, new_mixed, stats = refresh(test, mixed, validated)
    status = lambda rows: sum(r["validation"]["status"] == "human_verified" for r in rows)  # noqa: E731
    print(json.dumps({"test": len(new_test), "human_verified_before": status(test), "human_verified_now": status(new_test), "mixed": len(new_mixed), **stats}, indent=1))
    if args.write:
        _save(splits / TEST, new_test)
        _save(splits / MIXED, new_mixed)
        for folder in (TEST.parent, MIXED.parent):
            old = json.loads((splits / folder / "manifest.json").read_text(encoding="utf-8"))
            write_manifest(splits / folder, dataset=old["dataset"], config=old["config"])
    if args.freeze:
        if (new_test, new_mixed) != (list(iter_jsonl(splits / TEST)), list(iter_jsonl(splits / MIXED))):
            raise SystemExit("run --write first: the test files do not hold the newest labels")
        frozen.write_text(json.dumps({"date": utc_now(), "sha256": digests(splits)}, indent=1), encoding="utf-8")
        print("frozen ->", frozen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
