"""Tests for the L1 regex engine (src/detect). Run with `python tests/test_detect.py` or pytest.
All numbers are synthetic."""

import random
import sys
import time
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
            assert d.decoded == f"birth date 1992-03-01, sex {'female' if female else 'male'}"
            assert "1992" not in " ".join(d.reasons)             # personal data stays out of the loggable part
            assert "decoded" not in d.to_dict() and "value" not in d.to_dict() and d.to_dict(personal=True)["value"] == v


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
    assert found("card 4242 4242 4242 4242") == [("CREDIT_CARD", "4242 4242 4242 4242")]     # a demo card still counts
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


def masked(cases):
    """(text, expected mask) pairs; reports every difference at once."""
    wrong = [(t, mask(t), want) for t, want in cases if mask(t) != want]
    assert not wrong, wrong


CARD = card.card_for("per-1-1").number if len(card.card_for("per-1-1").number) == 16 else "4242424281937500"
CARD_4 = " ".join(CARD[i:i + 4] for i in range(0, 16, 4))


def test_rejected_candidate_does_not_hide_the_next():
    masked([(f"{CARD_4} 123", "[CREDIT_CARD] 123"), (f"exp 1227 {CARD_4}", "exp 1227 [CREDIT_CARD]"),
            ("OTP 0123 077 123 4567", "OTP 0123 [PHONE]"), ("Flat 0112 077 123 4567", "Flat 0112 [PHONE]")])


def test_words_about_something_else_do_not_delete_real_values():
    masked([("Deliver my order, my number is 0771234567", "Deliver my order, my number is [PHONE]"),
            ("parcel eka gena 0771234567 call karanna", "parcel eka gena [PHONE] call karanna"),
            ("a lot of people, 0771234567", "a lot of people, [PHONE]"),
            ("මගේ ඇණවුම ගැන 0771234567 අමතන්න", "මගේ ඇණවුම ගැන [PHONE] අමතන්න"),
            ("என் ஆர்டர் பற்றி 0771234567 அழைக்கவும்", "என் ஆர்டர் பற்றி [PHONE] அழைக்கவும்"),
            ("My account is locked, 199212345678", "My account is locked, [NIC]"),
            (f"my order was charged to {CARD}", "my order was charged to [CREDIT_CARD]")])


def test_doubtful_values_are_kept_for_the_merger():
    for t in ("order number 0771234567", "invoice number එක 199212345678", "கணக்கு எண் 199212345678"):
        assert detect(t) == []
        (d,) = detect(t, min_score=0)
        assert d.score < 0.5 and "but the words before it suggest" in " ".join(d.reasons), d


def test_score_bands_follow_the_context():
    def score(t):
        return detect(t, 0)[0].score
    for t in ("my id 199212345678", "ID: 199212345678", "මගේ id එක 199212345678", "call 0771234567"):
        assert score(t) >= 0.9, t
    for t in ("student id 199212345678", "booking ID is 199212345678", "jathika pola ekata 199212345678", "0771234567",
              "android " + "b" * 56 + " 199212345678", "199212345678 " + "c" * 25 + " nice"):     # no cue, or a cut-off word
        assert 0.5 <= score(t) < 0.9, t


def test_more_ways_to_write_numbers():
    for t in ("+94 (77) 123 4567", "077/1234567", "077  123  4567", "077 - 123 4567", "+94 077 123 4567", "0112 345 678",
              "(077) 123 4567", "077\u200b1234567", "\uff10\uff17\uff171234567"):
        assert mask(t) == "[PHONE]", t
    masked([("0771234567-0712345678", "[PHONE]-[PHONE]"), ("077 123 4567 071 234 5678", "[PHONE] [PHONE]"),
            ("Tel0771234567", "Tel[PHONE]"), ("call 94 77 123 4567", "call [PHONE]")])
    for v in ("92 123 4567 V", "92-123-4567V", "1992 123 4567 8", "19921234 5678", "9212\u200b34567V"):
        assert mask(f"NIC {v}") == "NIC [NIC]", v
    masked([("NIC921234567V", "NIC[NIC]"), ("921234567Vta", "[NIC]ta"), ("WP CAB-1234ta", "[VEHICLE_NUMBER]ta"),
            ("cvv:123", "cvv:[CREDIT_CARD]"), ("CVV2 123", "CVV2 [CREDIT_CARD]"), ("cvv-123", "cvv-[CREDIT_CARD]")])


def test_offsets_with_invisible_characters_point_into_the_original():
    t = "x\u200b 077\u200b123\u200d4567\u200b, a@example.com"
    ds = detect(t)
    assert [t[d.start:d.end] for d in ds] == [d.value for d in ds] == ["077\u200b123\u200d4567", "a@example.com"]


def test_links():
    masked([("https://wa.me/94771234567", "https://wa.me/[PHONE]"), ("https://x.lk/item/0771234567", "https://x.lk/item/0771234567"),
            ("https://x.lk/f?nic=199212345678&phone=0771234567", "https://x.lk/f?nic=[NIC]&phone=[PHONE]"),
            ("postgres://admin:secret@db.example.com", "postgres://admin:secret@db.example.com")])


def test_email_edges():
    masked([("_kamal@example.com", "[EMAIL]"), ("...kamal@example.com", "...[EMAIL]"), ("kamal..x@example.com", "[EMAIL]"),
            ("KAMAL@EXAMPLE.LKta", "[EMAIL]ta"), ("kamal@example.com.Please reply", "[EMAIL].Please reply"),
            ("kamal@gmail.comMy NIC", "[EMAIL]My NIC"), ("kamal\uff20example.com", "[EMAIL]")])


def test_ordinary_text_is_left_alone():
    for t in ("UP TO 2024", "WP IN 2024", "my bus leaves at 10 2024", "car costs 25 5000", "registered 12-2024", "my car is a BMW 2020",
              "ප්\u200dරථම පිටුව 12-3456", "கிரெடிட் கார்டு 12 3456", "කාර්යාලය CAB-1234", "a::b", "face::add()", "fe80::1",
              "node version is 1.2.3.4", "ver. 1.2.3.4", "ISO9001-123456", "commit A1B2C3D4E5F6A7B8C", "what is a cvv? I paid 500 rupees",
              "CVV shown in 2025 policy", "cid branch room 204", "+100000000 rupees", "921234567 x 3", "1992 1234 5678 9010",
              "071 234 5678 9012", "hash 0712345678abcdef"):
        assert mask(t) == t, (t, mask(t))


def test_mapped_ipv6_is_masked_whole():
    masked([("::ffff:8.8.8.8", "[IP_ADDRESS]"), ("IP:203.0.113.9", "IP:[IP_ADDRESS]"), ("IP :203.0.113.9 x", "IP :[IP_ADDRESS] x")])


def test_impossible_leap_day_is_not_explained_as_a_date():
    (d,) = detect("NIC 910601234V")                # day 60 = 29 Feb, but 1991 had none
    assert d.subtype == "NIC_OLD" and d.decoded is None
    assert detect("NIC 920601234V")[0].decoded == "birth date 1992-02-29, sex male"


def test_random_text_keeps_offsets_valid():
    rng = random.Random(5)
    bits = ["0771234567", "077 123 4567", "921234567V", "199212345678", "a.b@example.com", CARD, CARD_4, "203.0.113.9", "2001:db8::1",
            "WP CAB-1234", "CAB-1234", "cvv 123", "NZE141-6012345", "order", "car", "call", "NIC", "ගිණුම", "எண்", "ශ්\u200dරී", "\u200b",
            "\u00a0", "\uff11", " ", "\n", "-", ".", ":", "+94", "0", "9", "(", ")", "https://x.lk/?a=", "\U0001f600", "ta"]
    for _ in range(3000):
        t = "".join(rng.choice(bits) for _ in range(rng.randint(1, 14)))
        for low in (0, 0.5):
            ds = detect(t, low)
            assert all(t[d.start:d.end] == d.value and d.value for d in ds), t
            assert all(a.end <= b.start for a, b in zip(ds, ds[1:])), t


def test_long_input_stays_fast():
    for bit in ("kamal@example.com, ", "203.0.113.9 ", "cvv 123 ", "NZE141-6012345 CAB-1234 ", "0771234567 ", "199212345678 ",
                "1 ", "a@a.", "a:", "0 ", "http://a=1"):
        t = (bit * 4000)[:40_000]
        t0 = time.perf_counter()
        detect(t)
        assert time.perf_counter() - t0 < 4, (bit, time.perf_counter() - t0)      # version 1 needed 4.5 s and grew fourfold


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
