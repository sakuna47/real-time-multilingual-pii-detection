"""Tests for the L1 regex engine (src/detect). Run with `python tests/test_detect.py` or pytest.
All numbers are synthetic."""

import random
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detect.evaluate import evaluate, type_of  # noqa: E402
from src.detect.regex_engine import card_network, detect, mask  # noqa: E402
from src.sl_gen import card, negatives, nic, phone  # noqa: E402


def found(text):
    return [(type_of(d.label, d.subtype) or d.label, d.value) for d in detect(text)]


def test_nic_old_and_new_with_explanation():
    rng = random.Random(1)
    for female in (True, False):
        for v, sub in ((nic.make_old(date(1992, 3, 1), female, rng), "NIC_OLD"),
                       (nic.make_new(date(1992, 3, 1), female, rng), "NIC_NEW")):
            (d,) = detect(f"My NIC is {v}.")
            assert (d.label, d.subtype, d.value) == ("ID_NUMBER", sub, v)
            why = " ".join(d.reasons)
            assert "1992-03-01" in why and why.count("female" if female else "sex male") == 1, why


def test_nic_impossible_values_rejected():
    assert found("NIC 924001234V") == []          # day code 400: between the male and female ranges
    assert found("NIC 999912345678") == []        # year 9999
    assert found("NIC 199590012345") == []        # day code 900


def test_twelve_digits_depend_on_context():
    v = "199512345678"
    assert found(f"මගේ හැඳුනුම්පත් අංකය {v}") == [("NIC", v)]
    assert found(f"எனது அடையாள அட்டை எண் {v}") == [("NIC", v)]
    assert found(f"invoice number eka {v}.") == []
    assert found(f"ගිණුම් අංකය: {v}") == []
    assert found(f"The invoice is ready. My NIC is {v}") == [("NIC", v)]     # nearest word decides


def test_phone_all_generated_formats():
    rng = random.Random(2)
    for fmt in phone.FORMATS:
        for nsn, sub in ((phone.mobile(rng), "MOBILE"), (phone.landline(rng), "LANDLINE")):
            v = phone.FORMATS[fmt](nsn)
            (d,) = detect(f"call {v} today")
            assert (d.label, d.subtype, d.value) == ("PHONE", sub, v), (fmt, v)


def test_phone_look_alikes():
    assert found("tracking number 0771234567") == []
    assert found("time 05-11-2024 14:35") == []
    assert found("code 0731234567") == []         # 073 is not assigned
    assert found("771234567") == [] and found("phone: 771234567") == [("PHONE", "771234567")]


def test_endings_attached_to_values():
    assert found("0771234567ට කතා කරන්න") == [("PHONE", "0771234567")]
    assert found("0771234567ta call karanna") == [("PHONE", "0771234567")]
    assert found("kamal@example.lk-ல அனுப்பு") == [("EMAIL", "kamal@example.lk")]
    assert found("kamal@example.lkla irukku") == [("EMAIL", "kamal@example.lk")]
    assert found("IP 198.51.100.250ku block pannu") == [("IP_ADDRESS", "198.51.100.250")]


def test_card_needs_network_and_luhn():
    c = card.card_for("per-1-1").number
    assert found(f"card {c}") == [("CREDIT_CARD", c)]
    bad = c[:-1] + str((int(c[-1]) + 1) % 10)
    assert found(f"card {bad}") == []
    assert card_network("4242424242424242") == "Visa" and card_network("9999999999999995") is None
    assert found("CVV: 123") == [("CVV", "123")] and found("123 apples") == []
    assert found("CVV 6528") == [("CVV", "6528")]  # not a number plate


def test_ip_addresses():
    assert found("from 203.0.113.9 and 2001:db8::1") == [("IP_ADDRESS", "203.0.113.9"), ("IP_ADDRESS", "2001:db8::1")]
    for t in ("router 192.168.1.1", "mask 255.255.255.0", "999.1.1.1", "version 1.2.3.4", "at 12:30:45"):
        assert found(t) == [], t


def test_vehicle_numbers():
    assert found("WP CAB-1234") == [("PLATE", "WP CAB-1234")]
    assert found("මගේ වාහනය CAB-1234") == [("PLATE", "CAB-1234")]
    assert found("vehicle 19-1234") == [("PLATE", "19-1234")]
    assert found("12 ශ්‍රී 3456") == [("PLATE", "12 ශ්‍රී 3456")]
    for t in ("batch code LOT-1234", "pages 19-1234", "ISO 9001", "MAY 2024"):
        assert found(t) == [], t
    assert found("VIN: NZE141-6012345") == [("CHASSIS", "NZE141-6012345")]


def test_offsets_never_overlap_and_survive_odd_characters():
    text = "ආයුබෝවන් 077 123 4567 / +94‑77‑1234567, a.b@example.com, NIC 921234567V"
    ds = detect(text)
    assert [d.label for d in ds] == ["PHONE", "PHONE", "EMAIL", "ID_NUMBER"]
    assert all(text[d.start:d.end] == d.value for d in ds)
    assert all(a.end <= b.start for a, b in zip(ds, ds[1:]))
    assert mask("call 0771234567 NIC 921234567V") == "call [PHONE] NIC [NIC]"
    assert detect("") == []


def test_negatives_skip_sentences_with_contacts():
    args = ({"dataset": "test", "license": "MIT"}, "si-en")
    ok = "අද හොඳ දවසක් guys, මම හෙට එනවා"
    assert negatives.make("t:1", ok, *args, random.Random(1)) is not None
    assert negatives.make("t:2", ok + " call 0771234567", *args, random.Random(1)) is None
    assert negatives.make("si_en_social:003297", ok, *args, random.Random(1)) is None    # excluded source
    assert negatives.make("t:3", ok + " a.b@example.com", *args, random.Random(1)) is None


def test_evaluate_counts():
    def rec(text, spans, **kw):
        return {"id": "x", "text": text, "spans": spans, "tags": [], "ext": {"variety": "si"}, **kw}
    ok = rec("a@example.com", [{"start": 0, "end": 13, "label": "EMAIL", "subtype": None}])
    miss = rec("nothing", [{"start": 0, "end": 7, "label": "PHONE", "subtype": None}])
    neg = rec("0771234567", [], tags=["hard_negative"])
    r, _ = evaluate([ok, miss, neg])
    assert r["by_type"]["EMAIL"]["f1"] == 1.0 and r["by_type"]["PHONE"]["fn"] == 1
    assert r["hard_negatives"]["false_positive_rate"] == 1.0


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
