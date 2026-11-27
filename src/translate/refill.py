"""Re-run only the fill step on generated records (no LLM, no cost).

    python -m src.translate.refill data/generated/sri_lankan            # all sources
    python -m src.translate.refill data/generated/sri_lankan --dry-run  # count what would change

Each record keeps its masked translation (`ext.masked_target`), id, models and group; names,
numbers and addresses are filled again with the current filler (FILLER_VERSION), so fixes to
fill.py reach records that were already paid for. Records a human has reviewed (validation.human
in the validated copy) are left exactly as they are. Run `python -m src.validate.checks` after.

--avoid-train-values (2026-11-27): train records are filled first; then every validate/test record whose
values (any label) also occur in a train record is filled again with fresh personas until none does
(up to REDRAW_TRIES), so no test value is seen in training. With --resample-reviewed this also applies to
human-reviewed validate/test records; the checks step then sends them back to review (changed_after_review).

Slots come from re-masking the source record when it is in data/sources (exact), otherwise they
are rebuilt from the record itself: label from the token, person/part from the spans and value
formats, and a postcode field guessed from its position (after a city, or next to "postal code").
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import utc_now
from ..pii_data.manifest import write_manifest
from ..pii_data.record import validate_record
from ..sl_gen import varieties
from ..sl_gen.personas import PersonaFactory, pool_for
from . import placeholders as ph
from .fill import FILLER_VERSION, fill
from .mask import mask
from ..pii_data.split import split_of

REDRAW_TRIES = 60

POSTAL_WORDS = re.compile(r"(postal|post\s*code|postcode|zip|තැපැල්|தபால்|அஞ்சல்|thapal|thepal)", re.I)


def guess_postcodes(text: str) -> set[str]:
    """ADDRESS tokens that are probably a postcode field: next to a postal-code word, or a later
    ADDRESS token that first appears after a city (street, city, ..., postcode)."""
    found = ph.find(text)
    first: dict[str, tuple[str, int]] = {}
    for tok, lab, st, _ in found:
        first.setdefault(tok, (lab, st))
    addr = sorted((st, t) for t, (lab, st) in first.items() if lab == "ADDRESS")
    cities = [st for t, (lab, st) in first.items() if lab == "LOCATION"]
    out = set()
    for i, (st, t) in enumerate(addr):
        near_word = any(POSTAL_WORDS.search(text[max(0, s - 40):s]) for tok, _, s, _ in found if tok == t)
        if near_word or (i > 0 and any(c < st for c in cities)):
            out.add(t)
    return out


def slots_from_record(rec: dict) -> dict[str, dict] | None:
    """Rebuild fill slots from a filled record: fill writes one span per placeholder occurrence."""
    text = rec["ext"]["masked_target"]
    found = ph.find(text)
    spans = sorted(rec["spans"], key=lambda s: s["start"])
    if len(found) != len(spans):
        return None
    fmts = dict(zip(dict.fromkeys(t for t, *_ in found), rec["ext"].get("value_formats") or []))
    postcodes = guess_postcodes(text)
    slots: dict[str, dict] = {}
    for (tok, label, _, _), sp in zip(found, spans):
        if tok in slots:
            continue
        if sp["label"] != label:
            return None
        fmt = fmts.get(tok, "")
        part = "full"
        if label == "PERSON" and fmt.endswith(("_first", "_last")):
            part = fmt.rsplit("_", 1)[1]
        if label == "ADDRESS" and tok in postcodes:
            part = "postcode"
        sub = None
        if label == "PHONE" and sp.get("subtype") == "LANDLINE":
            sub = "LANDLINE"
        if label == "ID_NUMBER" and sp.get("subtype") in ("PASSPORT", "DRIVING_LICENCE"):
            sub = sp["subtype"]
        slots[tok] = {"label": label, "subtype": sub, "entity": sp["entity_id"], "part": part, "original": ""}
    return slots


def load_sources() -> dict[str, dict]:
    out = {}
    for f in glob.glob(str(data_root() / "sources" / "*" / "*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
    return out


def reviewed_ids(validated_dir: Path) -> set[str]:
    ids = set()
    for f in validated_dir.glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if (r.get("validation") or {}).get("human"):
                        ids.add(r["id"])
    return ids


def span_values(rec: dict) -> set[tuple[str, str]]:
    return {(sp["label"], sp["value"]) for sp in rec.get("spans", [])}


def refill_record(rec: dict, src: dict | None, factory: PersonaFactory,
                  avoid: set[tuple[str, str]] | None = None) -> tuple[dict | None, str]:
    """Fill rec again. With `avoid`, re-draw (other personas and value choices) until no span value is in
    avoid; if every try collides, returns (None, "still_leaking")."""
    masked = (rec.get("ext") or {}).get("masked_target")
    if not masked:
        return None, "no masked_target"
    slots = None
    if src and src.get("spans"):
        m = mask(src)
        if set(ph.counts(masked)) <= set(m.slots):
            slots = {k: s.to_dict() for k, s in m.slots.items()}
    slots = slots or slots_from_record(rec)
    if not slots:
        return None, "slots not rebuildable"
    v = varieties.get(rec["ext"]["variety"])
    seed = rec["generation"]["seed"]
    base_key = f"{seed}:{rec['origin']['parent_id']}"
    for attempt in range(REDRAW_TRIES if avoid else 1):
        key = base_key if attempt == 0 else f"{base_key}:redraw{attempt}"
        filled, err = fill(masked, slots, v, factory, seed_key=key,
                           context=((src.get("text") or ""),) if src else ())
        if err:
            return None, err
        if not avoid or not ({(sp["label"], sp["value"]) for sp in filled["spans"]} & avoid):
            break
    else:
        return None, "still_leaking"
    new = copy.deepcopy(rec)
    new["text"], new["spans"], new["language"] = filled["text"], filled["spans"], filled["language"]
    new["tags"] = sorted(set(t for t in rec.get("tags", []) if t != "nic_dob_consistent") | set(filled["tags"]))
    new["ext"]["value_formats"], new["ext"]["persona_ids"] = filled["formats"], filled["persona_ids"]
    g = new["generation"]
    g["persona_id"] = filled["persona_ids"][0] if filled["persona_ids"] else None
    g["filler"] = {"name": "src.sl_gen.values", "version": FILLER_VERSION, "refilled_at": utc_now()}
    if key != base_key:
        g["filler"]["redraw"] = int(key.rsplit("redraw", 1)[1])
    new["validation"] = {"status": "auto_passed",
                         "checks": {"placeholders_preserved": True, "spans_match": True, "script_ok": True}}
    errors = validate_record(new)
    if errors:
        return None, "invalid after refill: " + "; ".join(errors[:3])
    return new, ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="generated folder, e.g. data/generated/sri_lankan")
    ap.add_argument("--dry-run", action="store_true", help="count changes, write nothing")
    ap.add_argument("--name-pools", action="store_true",
                    help="dev/test records draw names and places from the held-out pool, train records from "
                         "the train pool (no test name appears in training); see personas.name_pool")
    ap.add_argument("--avoid-train-values", action="store_true",
                    help="re-draw validate/test values until none also occurs in a train record")
    ap.add_argument("--resample-reviewed", action="store_true",
                    help="with --avoid-train-values: also re-draw human-reviewed validate/test records that "
                         "share a train value (they go back to review)")
    args = ap.parse_args(argv)
    root = data_root()
    folder = args.folder if args.folder.is_absolute() else Path.cwd() / args.folder
    rel_root = folder.resolve().relative_to((root / "generated").resolve())
    sources = load_sources()
    factories: dict[tuple, PersonaFactory] = {}
    stats: Counter = Counter()
    dirs = [folder] if any(folder.glob("*.jsonl")) else sorted(p for p in folder.iterdir() if p.is_dir())
    ap_avoid, resample = args.avoid_train_values, args.resample_reviewed

    def factory_for(rec: dict) -> PersonaFactory:
        seed = rec["generation"]["seed"]
        pool = pool_for(rec.get("group") or rec["id"]) if args.name_pools else None
        if (seed, pool) not in factories:
            factories[(seed, pool)] = PersonaFactory(seed=seed, pool=pool)
        return factories[(seed, pool)]

    # load everything first: with --avoid-train-values, train records are settled before validate/test
    work: list[tuple[Path, Path, list[dict]]] = []        # (dir, file, records)
    human_of: dict[Path, set[str]] = {}
    for d in dirs:
        if d.name.startswith("negatives"):   # no fill step; nothing to redo
            continue
        human_of[d] = reviewed_ids(root / "validated" / rel_root / d.relative_to(folder)) if d != folder \
            else reviewed_ids(root / "validated" / rel_root)
        for f in sorted(d.glob("*.jsonl")):
            if f.name == "rejected.jsonl":
                continue
            with open(f, encoding="utf-8") as fh:
                work.append((d, f, [json.loads(line) for line in fh if line.strip()]))

    def is_train(rec: dict) -> bool:
        return split_of(rec.get("group") or rec["id"]) == "train"

    def process(rec: dict, human: set[str], avoid: set | None) -> dict:
        reviewed = rec["id"] in human
        if reviewed and not (avoid is not None and resample and span_values(rec) & avoid):
            stats["kept: human-reviewed"] += 1
            return rec
        new, why = refill_record(rec, sources.get(rec["origin"]["parent_id"]), factory_for(rec), avoid)
        if new is None:
            stats[f"kept: {why.split(':')[0]}"] += 1
            return rec
        if new["text"] == rec["text"] and new["spans"] == rec["spans"]:
            stats["unchanged"] += 1
            return rec
        stats["refilled" + (" (reviewed, values re-drawn)" if reviewed else "")] += 1
        if new["generation"]["filler"].get("redraw"):
            stats["re-drawn to avoid train values"] += 1
        return new

    results: dict[tuple[Path, int], dict] = {}
    passes = [True, False] if ap_avoid else [None]
    avoid: set | None = None
    for train_pass in passes:
        for d, f, recs in work:
            for ri, rec in enumerate(recs):
                if train_pass is not None and is_train(rec) != train_pass:
                    continue
                results[(f, ri)] = process(rec, human_of[d], avoid if train_pass is False else None)
        if train_pass:
            avoid = set()
            for _, f, recs in work:
                for ri, rec in enumerate(recs):
                    if is_train(rec):
                        avoid |= span_values(results[(f, ri)])
    if ap_avoid:
        left = sum(bool(span_values(results[(f, ri)]) & avoid) for _, f, recs in work
                   for ri, rec in enumerate(recs) if not is_train(rec))
        stats["validate/test records still sharing a train value"] = left

    changed_dirs = set()
    for d, f, recs in work:
        out_lines = [results[(f, ri)] for ri in range(len(recs))]
        if any(o is not r for o, r in zip(out_lines, recs)):
            changed_dirs.add(d)
        if not args.dry_run:
            tmp = f.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                for r in out_lines:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(f)
    for d in changed_dirs:
        if not args.dry_run and (d / "manifest.json").exists():
            old = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            cfg = dict(old.get("config") or {})
            cfg.setdefault("refills", []).append({"at": utc_now(), "filler_version": FILLER_VERSION,
                                                  "avoid_train_values": ap_avoid})
            write_manifest(d, dataset=old.get("dataset", d.name), config=cfg, pattern="[!r]*.jsonl")
    for k, n in sorted(stats.items()):
        print(f"{k:32s} {n}")
    if args.dry_run:
        print("dry run: nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
