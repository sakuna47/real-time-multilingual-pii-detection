"""Deterministic checks for generated records (no LLM, no cost).

    python -m src.validate.checks data/generated/sri_lankan/nemotron            # one folder
    python -m src.validate.checks data/generated/sri_lankan                     # all sources

Each record gets validation.checks filled in and validation.status set to auto_passed or
auto_failed. Results go to <data_root>/validated/<same relative path>/ plus checks_report.json;
the generated files are not modified.

Checks
  schema            validate_record() (offsets, NFC, labels, declared scripts, ...)
  no_placeholders   no {LABEL_n} token and no source placeholder (LASTNAME1_B, USERNAME_F) left in the text
  variety_scripts   native script present (si, ta, *-en), absent (*-rom); both scripts in *-en
  nic_format        every NIC span decodes (old or new format)
  nic_dob           tag nic_dob_consistent is backed by a decodable NIC
  phone_format      every PHONE span is a Sri Lankan number (+94 / 0094 / 0 + 9 digits)
  email_format      every EMAIL span looks like an address
  card_luhn         every CREDIT_CARD/NUMBER span passes the Luhn check (CVV: 3-4 digits)
  vehicle_format    every VEHICLE_NUMBER span is a Sri Lankan plate (PLATE) or chassis number (CHASSIS)
  bank_account_format every BANK_ACCOUNT span has a length used by a bank in resources/sl/banks.csv
  localised         translated Nemotron records: no US context left outside the PII values (USA, US states,
                    SSN, $ amounts, US nationalities from the source's ethnicity field). WildChat/Aya are
                    real prompts where such mentions are natural, so they are not checked.
  card_term         romanised/mixed text does not call a credit card a "loan card" (Sinhala ණය = credit/loan)
A human "pass" verdict overrides the two content checks above (SOFT_CHECKS); format checks always count.
  cmi               Code-Mixing Index (Das & Gambäck) for *-en; fails below MIN_CMI (barely mixed)
  duplicate_text    exact duplicate text seen earlier in this run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..common.paths import data_root
from ..pii_data.record import detect_scripts, validate_record
from ..sl_gen import bank, card, nic, vehicle
from ..sl_gen.varieties import VARIETIES
from ..translate import placeholders as ph

PHONE_RE = re.compile(r"^(?:\+94|0094|0)[\s-]?\d{2}[\s-]?\d{3}[\s-]?\d{4}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
MIN_CMI = 5.0
# US context the translate prompt should have localised. "USA" only in capitals ("Usa" is Singlish for height).
FOREIGN_RE = re.compile(r"\bUSA\b|\$\s?\d|\b(?:U\.S\.|California|Texas|New York|Florida|Maricopa|SSN|dollars?"
                        r"|Mexican|Cuban)\b|(?i:\b(?:united states|social security|zip code|puerto rican)\b)")
LOAN_CARD_RE = re.compile(r"\bloan\s*/\s*debit\b|\bloan card\b", re.I)
# Placeholders of the source datasets that nobody filled: LASTNAME1_B, [TITLE_D], USERNAME_F, "{ PERSON_1}", [CITY].
# Not matched on purpose: table headings (LASTNAME1, POSTCODE) and log text ([ERROR])
LEFTOVER_RE = re.compile(r"\b(?:GIVENNAME|LASTNAME)\d*_[A-Z]|\bUSERNAME_[A-Z]\b|\[TITLE_[A-Z]\]|\[CITY\]"
                         r"|\{\s*[A-Z][A-Z_]*_\d+\s*\}", re.I)
SOFT_CHECKS = {"localised", "card_term"}
_TOKEN = re.compile(r"\w+", re.U)
SCRIPT_OF = {"Sinh": re.compile(r"[඀-෿]"), "Taml": re.compile(r"[஀-௿]"),
             "Latn": re.compile(r"[A-Za-z]")}


def has_leftover(text: str) -> bool:
    return bool(LEFTOVER_RE.search(text))


def _without_spans(rec: dict) -> str:
    """Text with PII values blanked, so names in Latin script don't count as English words."""
    text, out, pos = rec["text"], [], 0
    for s in sorted(rec["spans"], key=lambda s: s["start"]):
        out.append(text[pos:s["start"]])
        out.append(" ")
        pos = s["end"]
    out.append(text[pos:])
    return "".join(out)


def cmi(text: str, native: str) -> float:
    """Code-Mixing Index: 100 * (1 - max_lang_tokens / language_tokens); 0 = monolingual.
    Tokens are assigned to a language by script (native vs Latin); digits etc. are neutral."""
    counts = Counter()
    for tok in _TOKEN.findall(text):
        if SCRIPT_OF[native].search(tok):
            counts[native] += 1
        elif SCRIPT_OF["Latn"].search(tok):
            counts["Latn"] += 1
    n = sum(counts.values())
    if n == 0:
        return 0.0
    return round(100 * (1 - max(counts.values()) / n), 2)


def check_record(rec: dict, seen: set[str]) -> dict:
    c: dict = {}
    errors = validate_record(rec)
    c["schema"] = not errors
    if errors:
        c["schema_errors"] = errors[:3]
    c["no_placeholders"] = not ph.find(rec["text"]) and not has_leftover(rec["text"])

    code = (rec.get("ext") or {}).get("variety")
    v = VARIETIES.get(code)
    if v:
        scripts = set(detect_scripts(_without_spans(rec)))
        if v.romanized:
            c["variety_scripts"] = v.native_script not in scripts and "Latn" in scripts
        elif v.code_mixed:
            c["variety_scripts"] = {v.native_script, "Latn"} <= scripts
        else:
            c["variety_scripts"] = v.native_script in scripts
        if v.code_mixed and not v.romanized:
            c["cmi_value"] = cmi(_without_spans(rec), v.native_script)
            c["cmi"] = c["cmi_value"] >= MIN_CMI

    nics = [s for s in rec["spans"] if s["label"] == "ID_NUMBER" and (s.get("subtype") or "").startswith("NIC")]
    if nics:
        def decodes(value: str) -> bool:
            try:
                nic.decode(value)
                return True
            except ValueError:
                return False
        c["nic_format"] = all(decodes(s["value"]) for s in nics)
    if "nic_dob_consistent" in rec.get("tags", []):
        c["nic_dob"] = bool(nics) and c.get("nic_format", False)
    phones = [s["value"] for s in rec["spans"] if s["label"] == "PHONE"]
    if phones:
        c["phone_format"] = all(PHONE_RE.match(p) for p in phones)
    emails = [s["value"] for s in rec["spans"] if s["label"] == "EMAIL"]
    if emails:
        c["email_format"] = all(EMAIL_RE.match(e) for e in emails)
    cards = [s for s in rec["spans"] if s["label"] == "CREDIT_CARD"]
    if cards:
        c["card_luhn"] = all(re.fullmatch(r"\d{3,4}", s["value"]) if s.get("subtype") == "CVV"
                             else card.luhn_valid(s["value"]) and card.CARD_RE.match(s["value"])
                             for s in cards)
    vehicles = [s for s in rec["spans"] if s["label"] == "VEHICLE_NUMBER"]
    if vehicles:
        c["vehicle_format"] = all((vehicle.CHASSIS_RE if s.get("subtype") == "CHASSIS" else vehicle.PLATE_RE)
                                  .match(s["value"]) for s in vehicles)
    accounts = [s["value"] for s in rec["spans"] if s["label"] == "BANK_ACCOUNT"]
    if accounts:
        c["bank_account_format"] = all(re.fullmatch(r"[\d -]+", a) and bank.valid_length(a) for a in accounts)
    if rec["spans"] and str(rec.get("id", "")).startswith("nemotron"):
        c["localised"] = not FOREIGN_RE.search(_without_spans(rec))
    if rec["spans"] and LOAN_CARD_RE.search(rec["text"]):
        c["card_term"] = False
    key = rec["text"].casefold()
    c["duplicate_text"] = key not in seen   # True = not a duplicate
    seen.add(key)
    return c


def run(src: Path, dst: Path) -> dict:
    report: dict = {"files": {}, "failed_checks": Counter()}
    seen: set[str] = set()
    for path in sorted(src.rglob("*.jsonl")):
        if path.name == "rejected.jsonl":
            continue
        rel = path.relative_to(src)
        out_path = dst / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # keep judge and human results from an earlier run of this step (re-running must not lose reviews)
        kept: dict[str, dict] = {}
        waiting: set[str] = set()       # changed after review in an earlier run and not reviewed again yet
        if out_path.exists():
            for line in open(out_path, encoding="utf-8"):
                if line.strip():
                    old = json.loads(line)
                    ov = old.get("validation") or {}
                    if ov.get("human") or ov.get("judges"):
                        kept[old["id"]] = {**ov, "_text": old.get("text")}
                    elif "changed_after_review" in old.get("tags", []):
                        waiting.add(old["id"])
        n = passed = 0
        tmp_path = Path(str(out_path) + ".tmp")
        with open(path, encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8", newline="\n") as fout:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                checks = check_record(rec, seen)
                failed = [k for k, val in checks.items() if val is False]
                val = rec.setdefault("validation", {})
                val.setdefault("checks", {}).update(checks)
                if val.get("status") in (None, "unchecked", "auto_passed", "auto_failed"):
                    val["status"] = "auto_failed" if failed else "auto_passed"
                if rec["id"] in waiting:
                    rec["tags"] = sorted(set(rec.get("tags", [])) | {"changed_after_review"})
                old = kept.get(rec["id"])
                if old and old.get("_text") is not None and old["_text"] != rec["text"]:
                    # the text changed after review (held-out rewrite, values re-drawn): the old verdict
                    # was about other text, so drop it and send the record back to review
                    old = None
                    rec["tags"] = sorted(set(rec.get("tags", [])) | {"changed_after_review"})
                    report.setdefault("changed_after_review", []).append(rec["id"])
                if old:
                    for k in ("human", "judges"):
                        if old.get(k):
                            val[k] = old[k]
                    if not failed and old.get("status", "").startswith(("human_", "judge_")):
                        val["status"] = old["status"]
                    elif failed and set(failed) <= SOFT_CHECKS and old.get("status") == "human_verified":
                        val["status"] = "human_verified"     # a native speaker accepted it as it reads
                report["failed_checks"].update(failed)
                n += 1
                passed += not failed
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_path.replace(out_path)
        report["files"][str(rel)] = {"records": n, "passed": passed}
    report["failed_checks"] = dict(report["failed_checks"].most_common())
    report["records"] = sum(f["records"] for f in report["files"].values())
    report["passed"] = sum(f["passed"] for f in report["files"].values())
    (dst / "checks_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder under <data_root>/generated (or an absolute path)")
    args = ap.parse_args(argv)
    src = args.folder if args.folder.is_absolute() else Path.cwd() / args.folder
    if not src.exists():
        src = data_root() / args.folder
    try:
        rel = src.resolve().relative_to((data_root() / "generated").resolve())
    except ValueError:
        rel = Path(src.name)
    dst = data_root() / "validated" / rel
    r = run(src, dst)
    print(f"{r['passed']}/{r['records']} records passed -> {dst}")
    print("failed checks:", r["failed_checks"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
