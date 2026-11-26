"""Masked target text + slots -> v1 record with exact spans.

Placeholders are replaced left to right; each value's start/end is recorded while the
string is built, so spans are correct by construction. The same placeholder always gets
the same text. Each person entity gets its own persona; values not tied to a name use the
first person's persona, so NIC, date of birth and sex agree within a record. A persona's sex
follows the text when it says he/she (see gender.py); different placeholders of one label never
get the same text; a source postcode field gets a postcode, not a whole address.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata

from ..common.runinfo import git_commit, utc_now
from ..pii_data.record import LABEL_SETS, SCHEMA_VERSION, detect_scripts, validate_record
from ..sl_gen import bank as bankmod
from ..sl_gen import nic as nicmod
from ..sl_gen import values
from ..sl_gen.personas import PersonaFactory
from ..sl_gen.varieties import Variety
from . import gender
from . import placeholders as ph

# 1.1: persona sex from he/she cues, distinct values per placeholder, postcode-only fields
# 1.2: label set v2 values (BANK_ACCOUNT, CREDIT_CARD, VEHICLE_NUMBER); v1-only records fill exactly as in 1.1
FILLER_VERSION = "1.2"

# labels where two different placeholders must not get the same text
DISTINCT_LABELS = {"ADDRESS", "LOCATION", "PHONE", "EMAIL", "USERNAME", "IP_ADDRESS",
                   "BANK_ACCOUNT", "CREDIT_CARD", "VEHICLE_NUMBER"}
BANK_NAME_P = 0.25     # after a "...:" field label, sometimes write the bank name before the number
BANK_WORDS = re.compile(r"(bank|බැංකු|வங்கி|BOC|HNB)", re.I)   # a bank is already named: add none


def label_set_for(spans: list[dict], source_label_set: str | None = None) -> str:
    """v2 when the source is v2 or any span uses a v2-only label; otherwise v1 (old records stay v1)."""
    if source_label_set == "v2" or any(sp["label"] not in LABEL_SETS["v1"] for sp in spans):
        return "v2"
    return "v1"

ID_SUBTYPE_BY_FORMAT = {"nic:old": "NIC_OLD", "nic:new": "NIC_NEW", "id:passport": "PASSPORT",
                        "id:driving_licence": "DRIVING_LICENCE", "id:tin": "OTHER", "id:tin_hyphen": "OTHER"}


def _k(*parts: str) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:12], 16)


def fill(text: str, slots: dict[str, dict], v: Variety, factory: PersonaFactory, *, seed_key: str,
         context: tuple[str, ...] = ()) -> tuple[dict | None, str | None]:
    """Returns ({text, spans, language, persona_ids, formats, tags}, None) or (None, reason).
    `context`: other texts about the same record (the English source) used only for he/she cues."""
    found = ph.find(text)
    if not found:
        return None, "fill: no placeholders"
    if ph.stray(text):
        return None, f"fill: invalid tokens {ph.stray(text)[:3]}"
    missing = {t for t, *_ in found} - set(slots)
    if missing:
        return None, f"fill: unknown placeholders {sorted(missing)}"

    # personas: people in order of first appearance; 'primary' = first person (or its own persona)
    order: list[str] = []
    for tok, *_ in found:
        e = slots[tok]["entity"]
        if e not in order:
            order.append(e)
    people = [e for e in order if e != "primary"]
    sex = gender.hints(text, found, slots, context)     # entity -> female, where the text says so
    personas = {e: factory.make(_k(seed_key, e) % 1_000_000, female=sex.get(e)) for e in people}
    personas["primary"] = personas[people[0]] if people else factory.make(_k(seed_key, "primary") % 1_000_000)

    rng = random.Random(_k(seed_key, "values"))
    script_of = {e: values.script_for(v, rng) for e in order}   # one script per person per record
    # people whose city is also a LOCATION placeholder: leave the city out of their address
    city_elsewhere = {slots[t]["entity"] for t, lab, *_ in found if lab == "LOCATION"}
    rendered: dict[str, tuple[str, str]] = {}
    out, spans, pos = [], [], 0
    length = 0
    for tok, label, st, en in found:
        seg = unicodedata.normalize("NFC", text[pos:st])
        out.append(seg)
        length += len(seg)
        if tok not in rendered:
            s = slots[tok]
            val, fmt = values.render(label, s.get("subtype"), personas[s["entity"]], v, rng,
                                     s.get("part", "full"), script_of[s["entity"]],
                                     include_city=s["entity"] not in city_elsewhere)
            # different placeholders stand for different values in the source ("home" and "office"
            # address): if this one came out the same as an earlier one, use another persona's value
            taken = {rendered[t][0] for t in rendered if slots[t]["label"] == label}
            tries = 0
            while label in DISTINCT_LABELS and unicodedata.normalize("NFC", val) in taken and tries < 8:
                tries += 1
                alt = factory.make(_k(seed_key, s["entity"], tok, str(tries)) % 1_000_000,
                                   female=personas[s["entity"]].female)
                val, fmt = values.render(label, s.get("subtype"), alt, v, rng, s.get("part", "full"),
                                         script_of[s["entity"]],
                                         include_city=s["entity"] not in city_elsewhere)
            rendered[tok] = (unicodedata.normalize("NFC", val), fmt)
            if label == "BANK_ACCOUNT" and seg.rstrip().endswith(":") and not BANK_WORDS.search(seg[-60:])                     and rng.random() < BANK_NAME_P:
                # the bank name is not PII: it is written before the span, outside it
                acct = bankmod.account_for(personas[s["entity"]].id)
                lead = unicodedata.normalize("NFC", bankmod.bank_name(acct.bank, script_of[s["entity"]], rng)) + " "
                out.append(lead)
                length += len(lead)
                rendered[tok] = (rendered[tok][0], rendered[tok][1] + f"+named_{script_of[s['entity']]}")
        val, fmt = rendered[tok]
        s = slots[tok]
        sub = s.get("subtype")
        if label == "ID_NUMBER":   # subtype follows what was actually filled (an SSN slot becomes a NIC)
            sub = ID_SUBTYPE_BY_FORMAT.get(fmt.split("_")[0] if fmt.startswith("nic:") else fmt, sub)
        if label == "PHONE" and not sub:
            sub = "LANDLINE" if s.get("subtype") == "LANDLINE" else "MOBILE"
        spans.append({"start": length, "end": length + len(val), "label": label, "subtype": sub,
                      "value": val, "entity_id": s["entity"], "source_labels": [],
                      "script": (detect_scripts(val) or [None])[0]})
        out.append(val)
        length += len(val)
        pos = en
    tail = unicodedata.normalize("NFC", text[pos:])
    out.append(tail)
    final = "".join(out)
    if unicodedata.normalize("NFC", final) != final:
        return None, "fill: text not NFC at a value boundary"
    for sp in spans:   # values are plain strings; make sure offsets really point at them
        if final[sp["start"]:sp["end"]] != sp["value"]:
            return None, "fill: offset mismatch"

    scripts = set(detect_scripts(final))
    tags = []
    p = personas["primary"]
    has_nic = any(sp["label"] == "ID_NUMBER" and (sp["subtype"] or "").startswith("NIC") for sp in spans)
    if has_nic and any(sp["label"] == "DOB" for sp in spans):
        nic_ok = all(nicmod.consistent(sp["value"], p.dob, p.female) for sp in spans
                     if sp["label"] == "ID_NUMBER" and sp["entity_id"] in ("primary", people[0] if people else "primary"))
        if nic_ok:
            tags.append("nic_dob_consistent")
    return {
        "text": final, "spans": spans,
        "language": v.language_block(has_latin="Latn" in scripts, has_native=v.native_script in scripts),
        "persona_ids": sorted({pp.id for pp in personas.values()}),
        "formats": [rendered[t][1] for t in dict.fromkeys(t for t, *_ in found)],
        "tags": tags,
    }, None


def build_record(*, filled: dict, source: dict, variety: Variety, method: str, masked_target: str,
                 models: list[dict], extra_tags: list[str], seed: int, pipeline_version: str) -> dict:
    """Wrap a fill() result as a full v1 record and validate it."""
    src_prefix = source["id"].split(":", 1)[0]
    local = source["id"].rsplit(":", 1)[-1]
    rec = {
        "schema_version": SCHEMA_VERSION,
        "id": f"{src_prefix}-tr:{variety.lang}:{local}-{variety.code}",
        "text": filled["text"], "spans": filled["spans"],
        "label_set": label_set_for(filled["spans"], source.get("label_set")),
        "language": filled["language"], "domain": source.get("domain", "chat_prompt"), "region": "LK",
        "origin": {"method": method, "dataset": (source.get("origin") or {}).get("dataset"),
                   "source_id": (source.get("origin") or {}).get("source_id"), "parent_id": source["id"],
                   "template_id": None, "license": (source.get("origin") or {}).get("license")},
        "generation": {"pipeline": "src.translate.pipeline", "pipeline_version": pipeline_version,
                       "git_commit": git_commit(), "seed": seed, "created_at": utc_now(), "models": models,
                       "filler": {"name": "src.sl_gen.values", "version": FILLER_VERSION},
                       "persona_id": filled["persona_ids"][0] if filled["persona_ids"] else None},
        "validation": {"status": "auto_passed",
                       "checks": {"placeholders_preserved": True, "spans_match": True, "script_ok": True}},
        "implicit": None, "distractors": [], "split": None, "group": source["id"],
        "tags": sorted(set(filled["tags"] + extra_tags)),
        "ext": {"variety": variety.code, "value_formats": filled["formats"],
                "persona_ids": filled["persona_ids"], "masked_target": masked_target},
    }
    errors = validate_record(rec)
    if errors:
        rec["validation"] = {"status": "auto_failed", "checks": {"errors": errors[:5]}}
    return rec
