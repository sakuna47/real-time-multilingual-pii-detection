"""Offline tests for label set v2: BANK_ACCOUNT, CREDIT_CARD, VEHICLE_NUMBER (generators, mapping,
placeholders, fill, checks, hard negatives). Run with `python tests/test_v2_labels.py` or pytest."""

import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PII_DATA_ROOT"] = tempfile.mkdtemp(prefix="pii_test_")
os.environ["PII_RESOURCES_DIR"] = tempfile.mkdtemp(prefix="pii_res_")

from src.llm.config import load_config  # noqa: E402
from src.pii_data.record import (LABEL_INFO, LABEL_SETS, XLMR_LABELS, training_label,  # noqa: E402
                                 validate_record)
from src.sl_gen import bank, card, negatives, resources, varieties, vehicle  # noqa: E402
from src.sl_gen.personas import PersonaFactory  # noqa: E402
from src.sources import nemotron_pii  # noqa: E402
from src.translate import placeholders as ph  # noqa: E402
from src.translate.fill import build_record, fill, label_set_for  # noqa: E402
from src.translate.mask import mask  # noqa: E402
from src.translate.pipeline import _label_list, _models  # noqa: E402
from src.validate.checks import check_record  # noqa: E402

cur = {"source": "fixture", "source_ref": "", "needs_review": "no", "people": 1}
resources.write_csv("first_names", [
    {"latin": "Kasun", "sinhala": "කසුන්", "tamil": "கசுன்", "gender": "m", **cur},
    {"latin": "Nimali", "sinhala": "නිමාලි", "tamil": "நிமாலி", "gender": "f", **cur}],
    ["latin", "sinhala", "tamil", "gender", "people", "source", "source_ref", "needs_review"])
resources.write_csv("surnames", [{"latin": "Perera", "sinhala": "පෙරේරා", "tamil": "பெரேரா", **cur}],
                    ["latin", "sinhala", "tamil", "people", "source", "source_ref", "needs_review"])
resources.write_csv("places", [{"latin": "Kandy", "sinhala": "මහනුවර", "tamil": "கண்டி", "postcode": "20000", **cur}],
                    ["latin", "sinhala", "tamil", "postcode", "source", "source_ref", "needs_review"])
resources.build(wikidata=False)
FACTORY = PersonaFactory(seed=1)


# ------------------------------------------------------------------ cards

def test_luhn_known_numbers():
    for good in ("4242 4242 4242 4242", "4111111111111111", "5555-5555-5555-4444", "378282246310005"):
        assert card.luhn_valid(good), good
    for bad in ("4242 4242 4242 4241", "4111111111111112", "1234", "abcd efgh ijkl mnop"):
        assert not card.luhn_valid(bad), bad
    assert card.luhn_check_digit("424242424242424") == "2"


def test_generated_cards_are_luhn_valid_test_bins():
    rng = random.Random(3)
    prefixes = tuple(b[1] for b in card.TEST_BINS)
    for i in range(300):
        c = card.card_for(f"per-x-{i}")
        assert c.number.startswith(prefixes) and card.luhn_valid(c.number)
        assert len(c.number) == (15 if c.network == "amex" else 16)
        assert len(c.cvv) == (4 if c.network == "amex" else 3) and c.cvv.isdigit()
        text, fmt = card.render(c, rng)
        assert card.luhn_valid(text) and card.CARD_RE.match(text), (text, fmt)
        assert fmt.startswith(f"card:{c.network}_")
    # grouped and ungrouped forms both appear
    fmts = {card.render(card.card_for("per-x-1"), random.Random(k))[1].split("_")[-1] for k in range(40)}
    assert fmts == {"spaced", "dashed", "plain"}
    assert card.FORMATS["spaced"]("378282246310005") == "3782 822463 10005"


def test_card_negatives_fail_luhn():
    rng = random.Random(5)
    for _ in range(300):
        v = negatives.value_for("order_number_card", rng)
        assert not card.luhn_valid(v), v
        assert len(v.replace(" ", "")) == 16


# ------------------------------------------------------------------ vehicles

def test_vehicle_plate_formats():
    rng = random.Random(7)
    seen = set()
    for i in range(400):
        v = vehicle.vehicle_for(f"per-y-{i}")
        text, fmt = vehicle.render_plate(v, rng, sinhala=(i % 2 == 0))
        assert vehicle.PLATE_RE.match(text), (text, fmt)
        seen.add(fmt.split("_")[0] if fmt.startswith("vehicle:sri") else fmt.rsplit("_", 1)[0])
        if fmt.startswith("vehicle:province"):
            assert text.split()[0] in vehicle.PROVINCES
        if fmt == "vehicle:sri_old":
            assert vehicle.SRI in text
        ch, cfmt = vehicle.render_chassis(v)
        assert vehicle.CHASSIS_RE.match(ch), ch
        if cfmt == "vehicle:chassis_vin":
            assert len(ch) == 17 and not set(ch) & set("IOQ")
    assert {"vehicle:province", "vehicle:no_province", "vehicle:numeric_old", "vehicle:sri"} <= seen, seen
    # the Sinhala "Sri" series never appears in non-Sinhala text, and is rare in Sinhala text
    assert all(not vehicle.render_plate(vehicle.vehicle_for(f"p{i}"), rng, sinhala=False)[1].startswith("vehicle:sri")
               for i in range(300))
    sri = sum(vehicle.render_plate(vehicle.vehicle_for(f"p{i}"), rng, sinhala=True)[1] == "vehicle:sri_old"
              for i in range(2000))
    assert 40 <= sri <= 170, sri


def test_vehicle_explicit_styles():
    v = vehicle.Vehicle(province="WP", series="CAB", number="1234", old_prefix="19", chassis="NZE141-6012345")
    rng = random.Random(0)
    assert vehicle.render_plate(v, rng, style="province", sep="dash") == ("WP CAB-1234", "vehicle:province_dash")
    assert vehicle.render_plate(v, rng, style="no_province", sep="none") == ("CAB1234", "vehicle:no_province_none")
    assert vehicle.render_plate(v, rng, style="numeric_old", sep="dash") == ("19-1234", "vehicle:numeric_old_dash")
    assert vehicle.render_plate(v, rng, style="sri_old")[0] == "19 ශ්‍රී 1234"
    assert vehicle.render_chassis(v) == ("NZE141-6012345", "vehicle:chassis_frame")
    assert not vehicle.PLATE_RE.match("ABCD-1234") and not vehicle.PLATE_RE.match("XX CAB-1234")


# ------------------------------------------------------------------ bank accounts

def test_bank_lengths_per_bank():
    lengths = {b["key"]: int(b["digits"]) for b in bank.banks()}
    assert lengths == {"boc": 10, "peoples": 15, "combank": 10, "hnb": 12, "sampath": 12}
    rng = random.Random(9)
    for i in range(300):
        a = bank.account_for(f"per-z-{i}")
        assert len(a.number) == lengths[a.bank] and a.number.isdigit()
        text, fmt = bank.render(a, rng)
        assert bank.digits_only(text) == a.number and bank.valid_length(text), (text, fmt)
    assert bank.account_for("per-z-1") == bank.account_for("per-z-1")        # deterministic
    assert all(b["needs_review"] == "yes" for b in bank.banks())             # agent-written si/ta names


# ------------------------------------------------------------------ label sets

def test_label_sets_are_additive():
    v1, v2 = LABEL_SETS["v1"], LABEL_SETS["v2"]
    assert set(v1) < set(v2) and all(v2[k] == v1[k] for k in v1)
    assert set(v2) - set(v1) == {"BANK_ACCOUNT", "CREDIT_CARD", "VEHICLE_NUMBER"}
    assert v2["CREDIT_CARD"] == {"NUMBER", "CVV"} and v2["VEHICLE_NUMBER"] == {"PLATE", "CHASSIS"}
    assert set(LABEL_INFO) == set(v2)
    assert {k for k, i in LABEL_INFO.items() if i["detector"] == "regex"} == {"CREDIT_CARD", "VEHICLE_NUMBER"}


def _rec(label_set, spans, text):
    return {"schema_version": "1.2", "id": "t:si:1", "text": text, "spans": spans, "label_set": label_set,
            "language": {"primary": "en", "langs": ["en"], "scripts": ["Latn"], "code_mixed": False,
                         "romanized": False},
            "domain": "chat_prompt", "origin": {"method": "original"}, "validation": {"status": "unchecked"}}


def test_v2_label_needs_v2_label_set():
    text = "card 4242424242424242"
    sp = [{"start": 5, "end": 21, "label": "CREDIT_CARD", "subtype": "NUMBER", "value": "4242424242424242"}]
    assert validate_record(_rec("v2", sp, text)) == []
    assert any("unknown label" in e for e in validate_record(_rec("v1", sp, text)))
    sp[0]["subtype"] = "PLATE"
    assert any("subtype" in e for e in validate_record(_rec("v2", sp, text)))
    old = [{"start": 0, "end": 4, "label": "PERSON", "subtype": None, "value": "card"}]
    assert validate_record(_rec("v1", old, text)) == [] and validate_record(_rec("v2", old, text)) == []


def test_training_label_mapping():
    def t(label, sub=None, target="xlmr"):
        return training_label({"label": label, "subtype": sub}, target)
    assert t("ID_NUMBER", "NIC_OLD") == "NIC" and t("ID_NUMBER", "NIC_NEW") == "NIC"
    assert t("ID_NUMBER", "PASSPORT") == "ID_NUMBER" and t("ID_NUMBER") == "ID_NUMBER"
    assert t("CREDIT_CARD", "NUMBER") is None and t("VEHICLE_NUMBER", "PLATE") is None
    assert t("BANK_ACCOUNT") == "BANK_ACCOUNT" and t("PERSON") == "PERSON"
    assert len(XLMR_LABELS) == 12
    assert t("CREDIT_CARD", "NUMBER", "regex") == "CREDIT_CARD" and t("CREDIT_CARD", "CVV", "regex") is None
    assert t("VEHICLE_NUMBER", "PLATE", "regex") == "VEHICLE_NUMBER"
    assert t("VEHICLE_NUMBER", "CHASSIS", "regex") is None
    assert t("ID_NUMBER", "NIC_NEW", "regex") == "NIC" and t("PERSON", None, "regex") is None


# ------------------------------------------------------------------ Nemotron mapping

def _nem_row(text, spans):
    return {"uid": "u9", "text": text, "spans": repr(spans), "document_format": "structured",
            "locale": "us", "domain": "Banking", "document_type": "Form"}


def test_nemotron_maps_v2_types():
    text = "Acct 0012345678 card 4242 4242 4242 4242 cvv 123 plate ABC-123 VIN 1HGCM82633A004352 Nimal"
    def at(s, label):
        i = text.index(" " + s) + 1          # whole token ("123" also occurs inside the account number)
        return {"start": i, "end": i + len(s), "text": s, "label": label}
    spans = [at("0012345678", "account_number"), at("4242 4242 4242 4242", "credit_debit_card"),
             at("123", "cvv"), at("ABC-123", "license_plate"), at("1HGCM82633A004352", "vehicle_identifier"),
             at("Nimal", "first_name")]
    rec, reason = nemotron_pii.convert(_nem_row(text, spans), "train")
    assert reason is None and validate_record(rec) == [], validate_record(rec)
    assert rec["label_set"] == "v2" and "has_unmapped_pii" not in rec["tags"]
    assert [(s["label"], s["subtype"]) for s in rec["spans"]] == [
        ("BANK_ACCOUNT", None), ("CREDIT_CARD", "NUMBER"), ("CREDIT_CARD", "CVV"), ("VEHICLE_NUMBER", "PLATE"),
        ("VEHICLE_NUMBER", "CHASSIS"), ("PERSON", None)]


def test_nemotron_routing_still_skipped_and_sensitive_is_O():
    text = "Routing 021000021 Buddhist Nimal"
    spans = [{"start": 8, "end": 17, "text": "021000021", "label": "bank_routing_number"},
             {"start": 18, "end": 26, "text": "Buddhist", "label": "religious_belief"},
             {"start": 27, "end": 32, "text": "Nimal", "label": "first_name"}]
    rec, _ = nemotron_pii.convert(_nem_row(text, spans), "train")
    assert "has_unmapped_pii" in rec["tags"] and rec["ext"]["unmapped_labels"] == ["bank_routing_number"]
    assert [s["label"] for s in rec["spans"]] == ["PERSON"]
    assert "bank_routing_number" in nemotron_pii.UNMAPPED_PII
    assert not ({"account_number", "credit_debit_card", "cvv", "license_plate", "vehicle_identifier"}
                & nemotron_pii.UNMAPPED_PII)


# ------------------------------------------------------------------ placeholders

def test_placeholder_regex_matches_every_v2_label():
    for label in LABEL_SETS["v2"]:
        tok = ph.token(label, 3)
        assert ph.find(f"x {tok}ට y") == [(tok, label, 2, 2 + len(tok))], label
        assert ph.stray(f"x {tok}") == []
    text = "{CREDIT_CARD_1} {BANK_ACCOUNT_12} {VEHICLE_NUMBER_2} {ID_NUMBER_1}"
    assert [lab for _, lab, *_ in ph.find(text)] == ["CREDIT_CARD", "BANK_ACCOUNT", "VEHICLE_NUMBER", "ID_NUMBER"]
    assert ph.stray("{CARD_NUMBER_1} {VEHICLE_1}") == ["{CARD_NUMBER_1}", "{VEHICLE_1}"]


# ------------------------------------------------------------------ fill

SRC_V2 = {
    "id": "nemotron:en:v2x", "domain": "form", "language": {"primary": "en"}, "label_set": "v2",
    "origin": {"dataset": "nvidia/Nemotron-PII", "source_id": "v2x", "license": "CC BY 4.0"},
}
SLOTS = {
    "{PERSON_1}": {"label": "PERSON", "subtype": None, "entity": "p1", "part": "full"},
    "{BANK_ACCOUNT_1}": {"label": "BANK_ACCOUNT", "subtype": None, "entity": "primary", "part": "full"},
    "{CREDIT_CARD_1}": {"label": "CREDIT_CARD", "subtype": "NUMBER", "entity": "primary", "part": "full"},
    "{CREDIT_CARD_2}": {"label": "CREDIT_CARD", "subtype": "CVV", "entity": "primary", "part": "full"},
    "{VEHICLE_NUMBER_1}": {"label": "VEHICLE_NUMBER", "subtype": "PLATE", "entity": "primary", "part": "full"},
    "{VEHICLE_NUMBER_2}": {"label": "VEHICLE_NUMBER", "subtype": "CHASSIS", "entity": "primary", "part": "full"},
}
TARGETS = {
    "si": "{PERSON_1}ගේ ගිණුම: {BANK_ACCOUNT_1}. කාඩ් {CREDIT_CARD_1} CVV {CREDIT_CARD_2}. වාහනය {VEHICLE_NUMBER_1}, චැසි {VEHICLE_NUMBER_2}.",
    "ta": "{PERSON_1} கணக்கு: {BANK_ACCOUNT_1}. அட்டை {CREDIT_CARD_1} CVV {CREDIT_CARD_2}. வாகனம் {VEHICLE_NUMBER_1}, சேசிஸ் {VEHICLE_NUMBER_2}.",
    "rom": "{PERSON_1}ge account: {BANK_ACCOUNT_1}. card {CREDIT_CARD_1} CVV {CREDIT_CARD_2}. wahanaya {VEHICLE_NUMBER_1}, chassis {VEHICLE_NUMBER_2}.",
}


def test_fill_v2_labels_all_varieties():
    named = 0
    for code in varieties.VARIETIES:
        v = varieties.get(code)
        for k in range(15):
            target = TARGETS["rom" if v.romanized else v.lang]
            filled, err = fill(target, SLOTS, v, FACTORY, seed_key=f"v2:{code}:{k}")
            assert err is None, err
            by = {(s["label"], s["subtype"]): s for s in filled["spans"]}
            card_sp, cvv_sp = by[("CREDIT_CARD", "NUMBER")], by[("CREDIT_CARD", "CVV")]
            assert card.luhn_valid(card_sp["value"])
            # card and CVV belong to the same synthetic card (Amex -> 4-digit CVV)
            assert len(cvv_sp["value"]) == (4 if len(card.re.sub(r"\D", "", card_sp["value"])) == 15 else 3)
            assert vehicle.PLATE_RE.match(by[("VEHICLE_NUMBER", "PLATE")]["value"])
            assert vehicle.CHASSIS_RE.match(by[("VEHICLE_NUMBER", "CHASSIS")]["value"])
            assert bank.valid_length(by[("BANK_ACCOUNT", None)]["value"])
            if v.romanized:
                assert vehicle.SRI not in filled["text"]
            if any("+named_" in f for f in filled["formats"]):
                named += 1
            rec = build_record(filled=filled, source=SRC_V2, variety=v, method="translated_placeholder",
                               masked_target=target, models=[], extra_tags=[], seed=1, pipeline_version="t")
            assert validate_record(rec) == [], validate_record(rec)
            assert rec["label_set"] == "v2"
            c = check_record(rec, set())
            assert c["card_luhn"] and c["vehicle_format"] and c["bank_account_format"], c
    assert named > 0       # the bank name is sometimes written before the number (outside the span)


def test_bank_name_lead_is_outside_the_span():
    v = varieties.get("si")
    for k in range(60):
        filled, err = fill("ගිණුම: {BANK_ACCOUNT_1}", {"{BANK_ACCOUNT_1}": SLOTS["{BANK_ACCOUNT_1}"]}, v, FACTORY,
                           seed_key=f"lead:{k}")
        assert err is None
        sp = filled["spans"][0]
        assert sp["value"] == filled["text"][sp["start"]:sp["end"]] and bank.valid_length(sp["value"])
        if "+named_" in filled["formats"][0]:
            assert filled["text"][len("ගිණුම: "):sp["start"]].strip()          # bank name before the span
            return
    raise AssertionError("bank name never written")


def test_no_bank_name_when_a_bank_is_already_named():
    for k in range(60):
        filled, _ = fill("HNB account: {BANK_ACCOUNT_1}", {"{BANK_ACCOUNT_1}": SLOTS["{BANK_ACCOUNT_1}"]},
                         varieties.get("si-rom"), FACTORY, seed_key=f"nolead:{k}")
        assert "+named_" not in filled["formats"][0]


def test_distinct_cards_get_distinct_numbers():
    slots = {"{CREDIT_CARD_1}": SLOTS["{CREDIT_CARD_1}"],
             "{CREDIT_CARD_3}": {**SLOTS["{CREDIT_CARD_1}"]}}
    for k in range(20):
        filled, _ = fill("a {CREDIT_CARD_1} b {CREDIT_CARD_3}", slots, varieties.get("si-rom"), FACTORY,
                         seed_key=f"d:{k}")
        a, b = [s["value"] for s in filled["spans"]]
        assert a != b and card.luhn_valid(a) and card.luhn_valid(b)


def test_label_set_for_records():
    assert label_set_for([{"label": "PERSON"}]) == "v1"
    assert label_set_for([{"label": "PERSON"}], "v2") == "v2"
    assert label_set_for([{"label": "BANK_ACCOUNT"}]) == "v2"


def test_mask_keeps_v2_subtypes():
    src = {**SRC_V2, "text": "card 4242 4242 4242 4242 cvv 123",
           "spans": [{"start": 5, "end": 24, "label": "CREDIT_CARD", "subtype": "NUMBER", "value": "4242 4242 4242 4242"},
                     {"start": 29, "end": 32, "label": "CREDIT_CARD", "subtype": "CVV", "value": "123"}]}
    m = mask(src)
    assert m.text == "card {CREDIT_CARD_1} cvv {CREDIT_CARD_2}"
    assert m.slots["{CREDIT_CARD_2}"].subtype == "CVV" and m.slots["{CREDIT_CARD_2}"].entity == "primary"


# ------------------------------------------------------------------ pipeline options

def test_pipeline_label_and_model_options():
    assert _label_list("BANK_ACCOUNT, CREDIT_CARD") == {"BANK_ACCOUNT", "CREDIT_CARD"}
    try:
        _label_list("CARD_NUMBER")
        raise AssertionError("unknown label accepted")
    except SystemExit:
        pass
    assert _models("translator=deepseek:deepseek-flash") == {"translator": "deepseek:deepseek-flash"}


def test_override_to_other_provider_drops_vertex_options():
    cfg = load_config(overrides={"translator": "deepseek:deepseek-flash"})
    r = cfg.role("translator")
    assert r.model == "deepseek:deepseek-flash"
    assert "thinking_budget" not in r.extra and "service_tier" not in r.extra
    assert r.params.get("temperature") == 0.2
    assert "service_tier" in cfg.role("codemixer").extra          # not overridden: unchanged


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if failed else 0)
