"""Tests for the merger of L1 (regex) and L2 (XLM-R). Offline: XLM-R's answers are written by hand.

    python tests/test_merge.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.detect.evaluate_merge import FILES, answers, gold_all, report  # noqa: E402
from src.detect.evaluate_merge import main as evaluate  # noqa: E402
from src.detect.merge import LIMITS, Detector, merge, type_of  # noqa: E402
from src.detect.regex_engine import detect  # noqa: E402
from src.validate import refresh_test as rt  # noqa: E402


def span(text, value, label, score=0.99):
    a = text.index(value)
    return {"start": a, "end": a + len(value), "label": label, "score": score}


def run(text, *spans):
    """{(type, value): layer} after merging"""
    return {(type_of(d), d.value): d.layer for d in merge(text, detect(text, 0), list(spans))}


def test_supported_number_needs_no_second_opinion():
    assert run("call me on 0774829163") == {("PHONE", "0774829163"): "L1"}


def test_unsupported_number_needs_xlmr():
    t = "0774829163 eka balanna"
    assert run(t) == {}
    assert run(t, span(t, "0774829163", "PHONE", 0.6)) == {}
    assert run(t, span(t, "0774829163", "PHONE")) == {("PHONE", "0774829163"): "L1+L2"}


def test_number_named_as_something_else_stays_out():
    assert run("order number 0774829163") == {}


def test_xlmr_cannot_invent_a_format():
    t = "my nic is 123 and phone 55"
    assert run(t, span(t, "123", "NIC"), span(t, "55", "PHONE")) == {}


def test_version_number_is_not_an_ip_address():
    t = "update to 8.8.4.4 today"
    assert run(t) == {}
    assert run(t, span(t, "8.8.4.4", "IP_ADDRESS")) == {("IP_ADDRESS", "8.8.4.4"): "L1+L2"}


def test_bank_account_needs_a_word_or_high_certainty():
    a, b = "my account number is 1002003004", "please check 1002003004"
    key = {("BANK_ACCOUNT", "1002003004"): "L2"}
    assert run(a, span(a, "1002003004", "BANK_ACCOUNT", 0.7)) == key
    assert run(b, span(b, "1002003004", "BANK_ACCOUNT", 0.95)) == {}
    assert run(b, span(b, "1002003004", "BANK_ACCOUNT", 0.995)) == key


def test_sixteen_digits_are_not_an_account():
    t = "account 1234 5678 9012 3456"
    assert run(t, span(t, "1234 5678 9012 3456", "BANK_ACCOUNT")) == {}


def test_card_wins_over_bank_account():
    t = "pay with card 4111 1111 1111 1111"
    assert run(t, span(t, "4111 1111 1111 1111", "BANK_ACCOUNT")) == {("CREDIT_CARD", "4111 1111 1111 1111"): "L1"}


def test_context_types_come_from_xlmr_above_the_limit():
    t = "mage nama Kamal, Kandy"
    assert run(t, span(t, "Kamal", "PERSON"), span(t, "Kandy", "LOCATION", LIMITS.model - 0.01)) == {("PERSON", "Kamal"): "L2"}


def test_password_word_lowers_the_limit_and_a_cut_password_is_completed():
    t = "password: Kamal@123, thanks"
    assert run(t, span(t, "Kamal@", "PASSWORD", 0.6)) == {("PASSWORD", "Kamal@123"): "L2"}
    assert run(t, span(t, "Kamal@123", "PASSWORD", 0.6)) == {("PASSWORD", "Kamal@123"): "L2"}
    t = "try Kamal@123 now"
    assert run(t, span(t, "Kamal@123", "PASSWORD", 0.6)) == {}


def test_simple_password_after_a_password_word():
    from src.detect.password_check import found, load
    rows = {g: [e for e in load() if e["group"] == g] for g in ("digits", "letters", "order", "none")}
    assert len(rows["digits"]) == 40 and all(found(e["text"], []) == [tuple(e["password"])] for e in rows["digits"])
    assert not any(found(e["text"], []) for e in rows["none"])
    assert not any(found(e["text"], [], rule=False) for e in rows["digits"])
    for text in ("PW-9812", "vehicle PW 9957", "send the password to 0771234567", "password 2024", "password: PY65Hm!YpQ", "password: ab1"):
        assert not found(text, []), text
    assert found("I set my password to 87654321", []) and found("password is 2024", [])


def test_xlmr_keeps_the_edges_of_a_password_it_knows():
    t = "password: Kamal123!"
    assert run(t, span(t, "Kamal123!", "PASSWORD", 0.99)) == {("PASSWORD", "Kamal123!"): "L2"}
    t = "my password is kamal123"
    assert run(t, span(t, "kamal123", "USERNAME", 0.99)) == {("PASSWORD", "kamal123"): "L1"}


def test_password_rule_is_fast_on_long_text():
    import time
    for text in ("password " * 2200, "password: " + "a" * 19000, "password" + " eka" * 5000, "password " + "'" * 19000):
        began = time.perf_counter()
        detect(text, 0)
        assert time.perf_counter() - began < 1, text[:20]


def test_output_is_ordered_disjoint_and_explained():
    t = "Kamal, call 0774829163 or kamal@example.lk"
    found = merge(t, detect(t, 0), [span(t, "Kamal", "PERSON"), span(t, "0774829163 or", "PHONE"), span(t, "kamal@example.lk", "EMAIL")])
    assert [type_of(d) for d in found] == ["PERSON", "PHONE", "EMAIL"]
    assert all(a.end <= b.start for a, b in zip(found, found[1:]))
    assert all(d.reasons and t[d.start:d.end] == d.value for d in found)
    assert found[1].value == "0774829163"                   # edges from the regex match


def test_works_without_a_model():
    for t in ("call 0774829163", "0774829163", "order number 0774829163", ""):
        assert Detector()(t) == detect(t)
    calls = Detector(tagger=lambda t: [span(t, "Kamal", "PERSON")])("mama Kamal")
    assert [d.value for d in calls] == ["Kamal"]


def test_evaluation_counts_all_types_and_refuses_test():
    t = "card 4111 1111 1111 1111 Kamal"
    gold = [{**span(t, "4111 1111 1111 1111", "CREDIT_CARD"), "subtype": "NUMBER"}, {**span(t, "Kamal", "PERSON"), "subtype": None}]
    rec = {"id": "x", "text": t, "spans": gold, "distractors": [], "tags": [], "language": {"primary": "en"}, "ext": {}}
    got = answers([rec], {"x": [span(t, "Kamal", "PERSON")]})
    assert len(gold_all(rec)) == 2
    assert report([rec], got["merged"])["micro"]["f1"] == 1.0
    assert report([rec], got["regex"])["micro"]["fn"] == report([rec], got["xlmr"])["micro"]["fn"] == 1
    assert {f for f in FILES if f.startswith("test")} == {k for k, v in FILES.items() if "test" in v} == {"test", "test_mixed", "test_english"}
    old, rt.data_root = rt.data_root, lambda: Path("no such folder")
    try:
        evaluate(["test"])
        raise AssertionError("test was scored without a freeze")
    except SystemExit as e:
        assert "not frozen" in str(e), e
    finally:
        rt.data_root = old


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, type(e).__name__, e)
    print(failed, "failed")
    sys.exit(1 if failed else 0)
