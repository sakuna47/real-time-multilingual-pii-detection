"""Hard negatives: real PII-free text + a clause with a PII-looking but harmless number.

    python -m src.sl_gen.negatives --n 400            # per variety
    python -m src.sl_gen.negatives --v2 --n 150       # look-alikes of the label-set-v2 types, in a new folder
    python -m src.sl_gen.negatives --tamil-mix --n 300 # ta-en + ta-rom (paid: DeepSeek code-mixing)
    python -m src.sl_gen.negatives --rewrite-heldout   # validate/test records get HELDOUT clause wordings (free)

Template hold-out: records whose group falls in the validate or test split always use the HELDOUT
clause wordings, train records the training tables, so the false-positive test sees unseen wordings.

The model must learn that a 12-digit invoice number or a 07X tracking number is not a NIC or
phone number when the context says so. Values go into `distractors[]` (never `spans`), and
records are tagged hard_negative.

Base texts (real, PII-free):
  si, ta   Aya prompts without personal intent       (Apache-2.0)
  si-en    NLPC-UOM code-mixed social media comments (MIT)
  si-rom   SinMix2Mono gold romanised Sinhala        (CC BY 4.0)
  ta-en / ta-rom: no real corpus found; --tamil-mix code-mixes real Aya Tamil sentences with the
           LLM (tag llm_codemixed_base) and appends a CLAUSES_TA_MIX clause

The clause wordings below were written for this project and need review by a native speaker.

--v2 adds look-alikes of the v2 types (card-shaped order numbers that fail the Luhn check, plate-shaped
batch codes, account-shaped receipt numbers) to generated/sri_lankan/negatives_v2/. It never rewrites
the existing negatives folder and skips base texts already used there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import unicodedata
from datetime import date, timedelta

from ..common.excluded import excluded_sources
from ..common.paths import data_root, sources_dir
from ..common.runinfo import git_commit, utc_now
from ..detect.regex_engine import detect
from ..pii_data.manifest import write_manifest
from ..pii_data.record import SCHEMA_VERSION, detect_scripts, validate_record
from .card import luhn_valid
from .varieties import get as get_variety

# kind -> per-variety clause; {X} is the distractor value
CLAUSES = {
    "invoice_number": {"si": "ඉන්වොයිස් අංකය {X} වේ.", "ta": "விலைப்பட்டியல் எண் {X}.",
                       "si-en": "invoice number එක {X}.", "si-rom": "invoice number eka {X}."},
    "tracking_number": {"si": "පාර්සලයේ ට්‍රැකින් අංකය {X}.", "ta": "பொதியின் கண்காணிப்பு எண் {X}.",
                        "si-en": "parcel එකේ tracking number එක {X}.", "si-rom": "parcel eke tracking number eka {X}."},
    "date_number": {"si": "{X} දින සිට අදාළ වේ.", "ta": "{X} திகதி முதல் பொருந்தும்.",
                    "si-en": "{X} date එකේ ඉඳන් apply වෙනවා.", "si-rom": "{X} date eke idan apply wenawa."},
    "product_code": {"si": "භාණ්ඩ කේතය {X}.", "ta": "பொருள் குறியீடு {X}.",
                     "si-en": "product code එක {X}.", "si-rom": "product code eka {X}."},
}
KIND_TO_SPEC = {"invoice_number": "invoice_number", "tracking_number": "reference_number",
                "date_number": "date_number", "product_code": "product_code"}

# label set v2 look-alikes (kept apart from CLAUSES so the v1 negatives regenerate unchanged).
# Wording written by the agent: needs native-speaker review.
CLAUSES_V2 = {
    "order_number_card": {"si": "ඇණවුම් අංකය {X}.", "ta": "ஆர்டர் எண் {X}.",
                          "si-en": "order number එක {X}.", "si-rom": "order number eka {X}."},
    "batch_code_plate": {"si": "තොග කේතය {X}.", "ta": "தொகுதி குறியீடு {X}.",
                         "si-en": "batch code එක {X}.", "si-rom": "batch code eka {X}."},
    "receipt_number_account": {"si": "රිසිට්පත් අංකය {X}.", "ta": "ரசீது எண் {X}.",
                               "si-en": "receipt number එක {X}.", "si-rom": "receipt number eka {X}."},
}
KIND_TO_SPEC.update({"order_number_card": "reference_number", "batch_code_plate": "product_code",
                     "receipt_number_account": "invoice_number"})

# Tamil code-mixed (ta-en) and romanised (ta-rom) clauses for all 7 kinds, used by --tamil-mix.
# Written by the agent (2026-11-26): needs native-speaker review.
CLAUSES_TA_MIX = {
    "invoice_number": {"ta-en": "invoice number {X} ஆகும்.", "ta-rom": "invoice number {X} aagum."},
    "tracking_number": {"ta-en": "parcel-இன் tracking number {X}.", "ta-rom": "parcel-oda tracking number {X}."},
    "date_number": {"ta-en": "{X} date-இலிருந்து apply ஆகும்.", "ta-rom": "{X} date-la irundhu apply aagum."},
    "product_code": {"ta-en": "product code {X} ஆகும்.", "ta-rom": "product code {X} dhaan."},
    "order_number_card": {"ta-en": "order number {X} ஆகும்.", "ta-rom": "order number {X} aagum."},
    "batch_code_plate": {"ta-en": "batch code {X} ஆகும்.", "ta-rom": "batch code {X} dhaan."},
    "receipt_number_account": {"ta-en": "receipt number {X} ஆகும்.", "ta-rom": "receipt number {X} aagum."},
}

# Held-out wordings (2026-11-26): used ONLY for records whose group falls in the validate or test split,
# so the false-positive test measures clause wordings the model never saw in training.
# Same kinds and values as the training tables; different words. Written by the agent: needs native review.
HELDOUT = {
    "invoice_number": {"si": "බිල්පත් අංකය {X} ලෙස සඳහන් කර ඇත.", "ta": "பில் இலக்கம் {X} என குறிப்பிடப்பட்டுள்ளது.",
                       "si-en": "bill number එක {X} කියලා දාලා තියෙනවා.", "si-rom": "bill number eka {X} kiyala dala thiyenawa.",
                       "ta-en": "bill number {X} என்று போட்டிருக்கு.", "ta-rom": "bill number {X} nu pottirukku."},
    "tracking_number": {"si": "කුරියර් යොමු අංකය {X} යි.", "ta": "கூரியர் குறிப்பு எண் {X}.",
                        "si-en": "courier reference එක {X}.", "si-rom": "courier reference eka {X}.",
                        "ta-en": "courier reference {X} ஆகும்.", "ta-rom": "courier reference {X} dhaan."},
    "date_number": {"si": "{X} දිනට නියමිතයි.", "ta": "{X} அன்று திட்டமிடப்பட்டுள்ளது.",
                    "si-en": "{X} date එකට schedule කරලා තියෙන්නේ.", "si-rom": "{X} date ekata schedule karala thiyenne.",
                    "ta-en": "{X} date-க்கு schedule செய்யப்பட்டுள்ளது.", "ta-rom": "{X} date-ku schedule pannirukaanga."},
    "product_code": {"si": "අයිතම අංකය {X} බලන්න.", "ta": "பொருள் இலக்கம் {X} பார்க்கவும்.",
                     "si-en": "item code එක {X} check කරන්න.", "si-rom": "item code eka {X} check karanna.",
                     "ta-en": "item code {X} check பண்ணுங்க.", "ta-rom": "item code {X} check pannunga."},
    "order_number_card": {"si": "ගනුදෙනු යොමු අංකය {X}.", "ta": "பரிவர்த்தனை குறிப்பு எண் {X}.",
                          "si-en": "transaction reference එක {X}.", "si-rom": "transaction reference eka {X}.",
                          "ta-en": "transaction reference {X} ஆகும்.", "ta-rom": "transaction reference {X} dhaan."},
    "batch_code_plate": {"si": "ගබඩා කේතය {X}.", "ta": "களஞ்சிய குறியீடு {X}.",
                         "si-en": "stock code එක {X}.", "si-rom": "stock code eka {X}.",
                         "ta-en": "stock code {X} ஆகும்.", "ta-rom": "stock code {X} dhaan."},
    "receipt_number_account": {"si": "ගෙවීම් යොමු අංකය {X}.", "ta": "கட்டண குறிப்பு எண் {X}.",
                               "si-en": "payment reference එක {X}.", "si-rom": "payment reference eka {X}.",
                               "ta-en": "payment reference {X} ஆகும்.", "ta-rom": "payment reference {X} dhaan."},
}


def is_heldout(group: str) -> bool:
    """True when this group's records go to the validate or test split (they get HELDOUT clauses)."""
    from ..pii_data.split import split_of
    return split_of(group, negative=True) != "train"


def value_for(kind: str, rng: random.Random) -> str:
    if kind == "invoice_number":      # 12 digits starting like a birth year: NIC-shaped on purpose
        return f"{rng.randint(1950, 2024)}{rng.randint(0, 99999999):08d}"
    if kind == "tracking_number":     # 07X + 7 digits: phone-shaped on purpose
        return f"07{rng.choice('0125678')}{rng.randint(0, 9999999):07d}"
    if kind == "date_number":
        d = date(2015, 1, 1) + timedelta(days=rng.randint(0, 4000))
        return d.strftime("%Y%m%d")
    if kind == "product_code":
        return f"{rng.choice(['SKU', 'PRD', 'ITM'])}-{rng.randint(1000, 99999)}"
    if kind == "order_number_card":   # 16 digits grouped like a card, Luhn-INVALID on purpose
        digits = "".join(str(rng.randint(0, 9)) for _ in range(16))
        if luhn_valid(digits):
            digits = digits[:-1] + str((int(digits[-1]) + 1) % 10)
        return " ".join(digits[i:i + 4] for i in range(0, 16, 4)) if rng.random() < 0.6 else digits
    if kind == "batch_code_plate":    # LETTERS-1234: shaped like a plate without province code
        return f"{rng.choice(['LOT', 'BTH', 'REF', 'STK'])}-{rng.randint(1000, 9999)}"
    if kind == "receipt_number_account":   # 10 or 12 digits: shaped like an account number
        return "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 12])))
    raise ValueError(kind)


def base_pool(variety: str) -> list[tuple[str, str, dict]]:
    """[(base_id, text, origin)] of PII-free real texts for a variety."""
    out = []
    if variety in ("si", "ta"):
        path = sources_dir("aya") / f"{variety}.jsonl"
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "personal_intent" not in r["tags"] and 20 <= len(r["text"]) <= 400 and "\n" not in r["text"].strip():
                out.append((r["id"], r["text"], r["origin"]))
    elif variety == "si-en":
        for line in open(sources_dir("codemix") / "si_en_social.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if {"Sinh", "Latn"} <= set(detect_scripts(r["text"])) and 20 <= len(r["text"]) <= 300:
                out.append((r["id"], r["text"], {"dataset": r["source"], "license": "MIT"}))
    elif variety == "si-rom":
        for line in open(sources_dir("codemix") / "singlish_gold.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if 20 <= len(r["rom"]) <= 300:
                out.append((r["id"], r["rom"], {"dataset": r["source"], "license": "CC BY 4.0"}))
    return out


def has_identifier(text: str) -> bool:
    """True if a base text already holds something that looks like a person's phone, NIC, email or card."""
    return any(d.label in ("PHONE", "ID_NUMBER", "EMAIL", "CREDIT_CARD") for d in detect(text))


def make(base_id: str, text: str, origin: dict, variety: str, rng: random.Random,
         clauses: dict | None = None, id_suffix: str = "") -> dict | None:
    clauses = clauses or CLAUSES
    v = get_variety(variety)
    kind = rng.choice(sorted(clauses))      # same draws for train and held-out records
    value = value_for(kind, rng)
    heldout = is_heldout(base_id)
    clause = (HELDOUT if heldout else clauses)[kind][variety]
    base = unicodedata.normalize("NFC", text.strip())
    if base_id in excluded_sources() or has_identifier(base):     # after the draws: other records stay the same
        return None
    sep = " " if base.endswith((".", "?", "!", "।")) else ". "
    prefix = base + sep + clause.split("{X}")[0]
    full = unicodedata.normalize("NFC", prefix + value + clause.split("{X}")[1])
    start = len(prefix)
    if full[start:start + len(value)] != value:
        return None
    scripts = set(detect_scripts(full))
    local = base_id.replace(":", "-")
    rec = {
        "schema_version": SCHEMA_VERSION, "id": f"neg:{v.lang}:{local}-{variety}{id_suffix}", "text": full, "spans": [],
        "label_set": "v1",
        "language": v.language_block(has_latin="Latn" in scripts, has_native=v.native_script in scripts),
        "domain": "chat_prompt", "region": "LK",
        "origin": {"method": "template_filled", "dataset": origin.get("dataset"), "source_id": base_id,
                   "parent_id": base_id, "template_id": f"neg:{kind}:{variety}" + (":heldout" if heldout else ""),
                   "license": origin.get("license")},
        "generation": {"pipeline": "src.sl_gen.negatives", "pipeline_version": "1.0", "git_commit": git_commit(),
                       "seed": None, "created_at": utc_now(), "models": []},
        "validation": {"status": "auto_passed", "checks": {"distractor_offsets": True}},
        "implicit": None,
        "distractors": [{"start": start, "end": start + len(value), "kind": KIND_TO_SPEC[kind]}],
        "split": None, "group": base_id, "tags": ["hard_negative"],
        "ext": {"variety": variety, "distractor_kind": kind, "clause_needs_review": True,
                "clause_set": "heldout" if heldout else "train"},
    }
    return rec if not validate_record(rec) else None


TABLE_OF_FOLDER = {"negatives": CLAUSES, "negatives_v2": CLAUSES_V2, "negatives_ta_mix": CLAUSES_TA_MIX}


def _reviewed_ids(folder: str) -> set[str]:
    ids = set()
    vdir = data_root() / "validated" / "sri_lankan" / folder
    for p in vdir.glob("*.jsonl"):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if str((r.get("validation") or {}).get("status", "")).startswith("human_"):
                ids.add(r["id"])
    return ids


def rewrite_heldout(dry_run: bool = False, include_reviewed: bool = False) -> dict:
    """Give existing validate/test negatives a HELDOUT clause in place (no LLM): cut the training clause
    off, append the held-out one with the same distractor value. Train records are left as they are;
    human-reviewed records too, unless include_reviewed (then they are tagged changed_after_review and
    the checks step drops their old verdict, so they go back to the review queue).
    Safe to re-run (records already held out are skipped)."""
    root = data_root() / "generated" / "sri_lankan"
    stats: dict = {}
    for folder, table in TABLE_OF_FOLDER.items():
        reviewed = _reviewed_ids(folder)
        c = {"rewritten": 0, "train": 0, "already_heldout": 0, "kept_reviewed": 0, "failed": 0}
        for path in sorted((root / folder).glob("*.jsonl")):
            recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            out = []
            for rec in recs:
                if not is_heldout(rec["group"]):
                    c["train"] += 1
                elif rec["origin"]["template_id"].endswith(":heldout"):
                    c["already_heldout"] += 1
                elif rec["id"] in reviewed and not include_reviewed:
                    c["kept_reviewed"] += 1
                else:
                    new = _swap_clause(rec, table)
                    if new is None:
                        c["failed"] += 1
                    else:
                        if rec["id"] in reviewed:
                            new["tags"] = sorted(set(new.get("tags", [])) | {"changed_after_review"})
                            c["rewritten_reviewed"] = c.get("rewritten_reviewed", 0) + 1
                        rec = new
                        c["rewritten"] += 1
                out.append(rec)
            if not dry_run:
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    for rec in out:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[folder] = c
    return stats


def rewrite_train(dry_run: bool = False) -> dict:
    """Give existing TRAIN negatives varied wordings in place (no LLM): each record keeps its base text and
    number, and a stable hash of its id picks the original clause or one of the accepted wordings
    (resources/sl/negative_wordings.csv). Validate/test and human-reviewed records are left as they are.
    Safe to re-run (records already changed are skipped)."""
    from .wordings import accepted
    extra = accepted()
    root = data_root() / "generated" / "sri_lankan"
    stats: dict = {}
    for folder, table in TABLE_OF_FOLDER.items():
        reviewed = _reviewed_ids(folder)
        c = {"rewritten": 0, "kept_original": 0, "already_done": 0, "kept_reviewed": 0, "heldout": 0, "failed": 0}
        for path in sorted((root / folder).glob("*.jsonl")):
            out = []
            for rec in [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]:
                options = [None, *extra.get((rec["ext"]["distractor_kind"], rec["ext"]["variety"]), [])]
                pick = options[int(hashlib.sha256(f"wording:{rec['id']}".encode()).hexdigest()[:8], 16) % len(options)]
                if is_heldout(rec["group"]):
                    c["heldout"] += 1
                elif rec["ext"].get("wording"):
                    c["already_done"] += 1
                elif rec["id"] in reviewed:
                    c["kept_reviewed"] += 1
                elif pick is None:
                    c["kept_original"] += 1
                elif (new := _swap_clause(rec, table, pick)) is None:
                    c["failed"] += 1
                else:
                    rec = new
                    c["rewritten"] += 1
                out.append(rec)
            if not dry_run:
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    for rec in out:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[folder] = c
    return stats


def _swap_clause(rec: dict, table: dict, wording: dict | None = None) -> dict | None:
    """Replace the training clause by the held-out one, or by `wording` (a row of negative_wordings.csv)."""
    kind, variety = rec["ext"]["distractor_kind"], rec["ext"]["variety"]
    old_pre, old_suf = table[kind][variety].split("{X}")
    d = rec["distractors"][0]
    text = rec["text"]
    value = text[d["start"]:d["end"]]
    cut = d["start"] - len(old_pre)
    if text[cut:d["start"]] != old_pre or text[d["end"]:] != old_suf:
        return None                       # text does not end with the expected training clause
    pre, suf = (wording["text"] if wording else HELDOUT[kind][variety]).split("{X}")
    prefix = text[:cut] + pre
    full = unicodedata.normalize("NFC", prefix + value + suf)
    start = len(prefix)
    if full[start:start + len(value)] != value:
        return None
    new = json.loads(json.dumps(rec))
    v = get_variety(variety)
    scripts = set(detect_scripts(full))
    new["text"] = full
    new["distractors"][0].update({"start": start, "end": start + len(value)})
    if wording:
        new["origin"]["template_id"] = f"neg:{kind}:{variety}:w{wording['id'].split(':')[1]}"
        new["ext"].update(wording=wording["id"], clause_needs_review=False)
    else:
        new["origin"]["template_id"] = f"neg:{kind}:{variety}:heldout"
        new["ext"]["clause_set"] = "heldout"
    new["language"] = v.language_block(has_latin="Latn" in scripts, has_native=v.native_script in scripts)
    return new if not validate_record(new) else None


def run(n: int, seed: int = 42, varieties: tuple[str, ...] = ("si", "ta", "si-en", "si-rom")) -> dict:
    out_dir = data_root() / "generated" / "sri_lankan" / "negatives"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for variety in varieties:
        pool = base_pool(variety)
        rng = random.Random(f"{seed}:{variety}")
        rng.shuffle(pool)
        written = 0
        with open(out_dir / f"{variety}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for base_id, text, origin in pool:
                if written >= n:
                    break
                rec = make(base_id, text, origin, variety, rng)
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
        stats[variety] = {"pool": len(pool), "written": written}
    write_manifest(out_dir, dataset="sri_lankan/negatives", config={"n": n, "seed": seed})
    return stats


def run_v2(n: int, seed: int = 42, varieties: tuple[str, ...] = ("si", "ta", "si-en", "si-rom")) -> dict:
    """Look-alikes of the v2 types in negatives_v2/. Base texts used by the existing negatives are skipped,
    so no text appears twice; the old folder is only read."""
    old_dir = data_root() / "generated" / "sri_lankan" / "negatives"
    used = set()
    for p in old_dir.glob("*.jsonl"):
        used.update(json.loads(l)["group"] for l in open(p, encoding="utf-8") if l.strip())
    out_dir = data_root() / "generated" / "sri_lankan" / "negatives_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for variety in varieties:
        pool = [b for b in base_pool(variety) if b[0] not in used]
        rng = random.Random(f"{seed}:v2:{variety}")
        rng.shuffle(pool)
        written = 0
        with open(out_dir / f"{variety}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for base_id, text, origin in pool:
                if written >= n:
                    break
                rec = make(base_id, text, origin, variety, rng, clauses=CLAUSES_V2, id_suffix="-v2")
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
        stats[variety] = {"pool": len(pool), "written": written}
    write_manifest(out_dir, dataset="sri_lankan/negatives_v2", config={"n": n, "seed": seed, "kinds": sorted(CLAUSES_V2)})
    return stats


def run_tamil_mix(n: int, seed: int = 42, dry_run: bool = False, model: str = "deepseek:deepseek-flash",
                  batch_size: int = 6, workers: int = 4) -> dict:
    """ta-en and ta-rom hard negatives (no real Tamil code-mixed PII-free corpus was found):
    real Aya Tamil sentences not used by any other negative are code-mixed / romanised by the
    codemixer role (same prompt and script checks as the pipeline), then a clause is appended.
    Writes generated/sri_lankan/negatives_ta_mix/{ta-en,ta-rom}.jsonl; re-running skips done bases."""
    from ..llm import get_llm
    from ..llm.config import load_config
    from ..llm.mock import MockClient
    from ..translate import steps
    root = data_root() / "generated" / "sri_lankan"
    used = set()
    for folder in ("negatives", "negatives_v2", "negatives_ta_mix"):
        for p in (root / folder).glob("*.jsonl"):
            used.update(json.loads(l)["group"] for l in open(p, encoding="utf-8") if l.strip())
    out_dir = root / "negatives_ta_mix"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(overrides={"codemixer": model})
    client = MockClient(handler=steps.dry_run_handler) if dry_run else None
    llm = get_llm("codemixer", config=cfg, dry_run=dry_run, run_id="neg-ta-mix", provider_client=client)
    pool = [b for b in base_pool("ta") if b[0] not in used and len(b[1]) <= 250]
    rng = random.Random(f"{seed}:ta-mix")
    rng.shuffle(pool)
    stats = {}
    for i, variety in enumerate(("ta-en", "ta-rom")):
        part = pool[i * n:(i + 1) * n]          # disjoint bases for the two varieties
        res = steps.codemix(llm, [t for _, t, _ in part], get_variety(variety), batch_size, workers, seed=seed)
        vrng = random.Random(f"{seed}:ta-mix:{variety}")
        written = failed = 0
        with open(out_dir / f"{variety}.jsonl", "a", encoding="utf-8", newline="\n") as f:
            for (base_id, _, origin), (mixed, err) in zip(part, res):
                if err:
                    failed += 1
                    continue
                rec = make(base_id, mixed, origin, variety, vrng, clauses=CLAUSES_TA_MIX, id_suffix="-mix")
                if not rec:
                    failed += 1
                    continue
                rec["generation"]["models"] = [llm.model_record("codemix_v1")]
                rec["tags"] = sorted(set(rec["tags"]) | {"llm_codemixed_base"})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        stats[variety] = {"bases": len(part), "written": written, "failed": failed}
    write_manifest(out_dir, dataset="sri_lankan/negatives_ta_mix",
                   config={"n": n, "seed": seed, "model": model, "kinds": sorted(CLAUSES_TA_MIX)})
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400, help="records per variety")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v2", action="store_true", help="look-alikes of the v2 types, written to negatives_v2/")
    ap.add_argument("--tamil-mix", action="store_true",
                    help="ta-en / ta-rom negatives from LLM code-mixed Aya Tamil (paid; writes negatives_ta_mix/)")
    ap.add_argument("--model", default="deepseek:deepseek-flash", help="--tamil-mix: codemixer model")
    ap.add_argument("--dry-run", action="store_true", help="--tamil-mix: offline fake model; --rewrite-heldout: count only")
    ap.add_argument("--rewrite-heldout", action="store_true",
                    help="give existing validate/test negatives the held-out clause wordings (no LLM)")
    ap.add_argument("--include-reviewed", action="store_true",
                    help="--rewrite-heldout: also rewrite human-reviewed records (they go back to review)")
    ap.add_argument("--rewrite-train", action="store_true",
                    help="give existing train negatives the accepted wordings of negative_wordings.csv (no LLM)")
    args = ap.parse_args(argv)
    if args.rewrite_train:
        print(json.dumps(rewrite_train(dry_run=args.dry_run), indent=2))
    elif args.rewrite_heldout:
        print(json.dumps(rewrite_heldout(dry_run=args.dry_run, include_reviewed=args.include_reviewed), indent=2))
    elif args.tamil_mix:
        print(json.dumps(run_tamil_mix(args.n, args.seed, dry_run=args.dry_run, model=args.model), indent=2))
    else:
        print(json.dumps(run_v2(args.n, args.seed) if args.v2 else run(args.n, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
