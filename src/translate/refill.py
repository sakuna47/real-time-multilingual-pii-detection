"""Re-run only the fill step on generated records (no LLM, no cost).

    python -m src.translate.refill data/generated/sri_lankan            # all sources
    python -m src.translate.refill data/generated/sri_lankan --dry-run  # count what would change

Each record keeps its masked translation (`ext.masked_target`), id, models and group; names,
numbers and addresses are filled again with the current filler (FILLER_VERSION), so fixes to
fill.py reach records that were already paid for. Records a human has reviewed (validation.human
in the validated copy) are left exactly as they are. Run `python -m src.validate.checks` after.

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


def refill_record(rec: dict, src: dict | None, factory: PersonaFactory) -> tuple[dict | None, str]:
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
    filled, err = fill(masked, slots, v, factory, seed_key=f"{seed}:{rec['origin']['parent_id']}",
                       context=((src.get("text") or ""),) if src else ())
    if err:
        return None, err
    new = copy.deepcopy(rec)
    new["text"], new["spans"], new["language"] = filled["text"], filled["spans"], filled["language"]
    new["tags"] = sorted(set(t for t in rec.get("tags", []) if t != "nic_dob_consistent") | set(filled["tags"]))
    new["ext"]["value_formats"], new["ext"]["persona_ids"] = filled["formats"], filled["persona_ids"]
    g = new["generation"]
    g["persona_id"] = filled["persona_ids"][0] if filled["persona_ids"] else None
    g["filler"] = {"name": "src.sl_gen.values", "version": FILLER_VERSION, "refilled_at": utc_now()}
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
    args = ap.parse_args(argv)
    root = data_root()
    folder = args.folder if args.folder.is_absolute() else Path.cwd() / args.folder
    rel_root = folder.resolve().relative_to((root / "generated").resolve())
    sources = load_sources()
    factories: dict[tuple, PersonaFactory] = {}
    stats: Counter = Counter()
    dirs = [folder] if any(folder.glob("*.jsonl")) else sorted(p for p in folder.iterdir() if p.is_dir())
    for d in dirs:
        if d.name.startswith("negatives"):   # no fill step; nothing to redo
            continue
        human = reviewed_ids(root / "validated" / rel_root / d.relative_to(folder)) if d != folder \
            else reviewed_ids(root / "validated" / rel_root)
        changed_any = False
        for f in sorted(d.glob("*.jsonl")):
            if f.name == "rejected.jsonl":
                continue
            out_lines = []
            with open(f, encoding="utf-8") as fh:
                recs = [json.loads(line) for line in fh if line.strip()]
            for rec in recs:
                if rec["id"] in human:
                    stats["kept: human-reviewed"] += 1
                    out_lines.append(rec)
                    continue
                seed = rec["generation"]["seed"]
                pool = pool_for(rec.get("group") or rec["id"]) if args.name_pools else None
                key = (seed, pool)
                if key not in factories:
                    factories[key] = PersonaFactory(seed=seed, pool=pool)
                factory = factories[key]
                new, why = refill_record(rec, sources.get(rec["origin"]["parent_id"]), factory)
                if new is None:
                    stats[f"kept: {why.split(':')[0]}"] += 1
                    out_lines.append(rec)
                elif new["text"] == rec["text"] and new["spans"] == rec["spans"]:
                    stats["unchanged"] += 1
                    out_lines.append(rec)
                else:
                    stats["refilled"] += 1
                    changed_any = True
                    out_lines.append(new)
            if not args.dry_run:
                tmp = f.with_suffix(".jsonl.tmp")
                with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                    for r in out_lines:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                tmp.replace(f)
        if changed_any and not args.dry_run and (d / "manifest.json").exists():
            old = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            cfg = dict(old.get("config") or {})
            cfg.setdefault("refills", []).append({"at": utc_now(), "filler_version": FILLER_VERSION})
            write_manifest(d, dataset=old.get("dataset", d.name), config=cfg, pattern="[!r]*.jsonl")
    for k, n in sorted(stats.items()):
        print(f"{k:32s} {n}")
    if args.dry_run:
        print("dry run: nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
