"""Tests for the ablation table (made-up prompts, no model, no data files). Run: python tests/test_ablation.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detect import ablation as a  # noqa: E402


def span(start, end, label, score=1.0):
    return {"start": start, "end": end, "label": label, "score": score}


def rec(i, spans, variety="si-en", group=None):
    return {"id": str(i), "group": group or str(i), "text": "x" * 60, "ext": {"variety": variety},
            "spans": [{"start": s, "end": e, "label": k, "subtype": sub} for s, e, k, sub in spans]}


def test_gliner_is_only_added_where_we_found_nothing():
    ours, more = [span(5, 10, "NIC")], [span(0, 5, "PERSON"), span(9, 12, "PHONE"), span(10, 14, "EMAIL")]
    assert a.add(ours, more) == [ours[0], more[0], more[2]] and a.add([], more) == more


def test_nic_and_phone_column():
    r = rec(1, [(0, 10, "ID_NUMBER", "NIC_OLD"), (20, 30, "PHONE", None), (40, 49, "ID_NUMBER", "PASSPORT"), (50, 55, "PERSON", None)])
    found = [span(0, 10, "ID_NUMBER"), span(40, 48, "NIC"), span(50, 55, "PERSON"), span(12, 18, "PHONE")]
    gold, pred = a.sets("nic_phone", [r], [found])
    assert gold == [{(0, 10, "ID_NUMBER"), (20, 30, "PHONE")}]
    assert pred == [{(0, 10, "ID_NUMBER"), (12, 18, "PHONE")}], "the passport is another ID number, the name does not count, the wrong phone does"
    gold, pred = a.sets("test", [r], [found])
    assert len(gold[0]) == 4 and len(pred[0]) == 4 and (40, 48, "ID_NUMBER") in pred[0]


def test_code_mixed_and_romanised_prompts():
    records = [rec(i, [], v) for i, v in enumerate(("si", "si-en", "si-rom", "ta", "ta-en", "ta-rom"))]
    assert a.rows_of("mixed_script", records) == [1, 2, 4, 5] and a.rows_of("test", records) == list(range(6))


def test_counts_are_joined_by_group():
    g, wrong = (0, 5, "PERSON"), (0, 4, "PERSON")
    c = a.counts([{g}, {g}, set()], [{g}, {wrong}, {wrong}], ["a", "b", "a"])
    assert c.tolist() == [[1, 2, 1], [0, 1, 1]] and round(float(a.f1(c.sum(0))), 4) == 0.4
    assert float(a.f1(np.zeros(3))) == 0.0


def test_the_bootstrap_is_paired_and_finds_a_real_difference():
    rng = np.random.default_rng(1)
    gold = np.full(300, 3)
    good, bad = rng.binomial(3, .95, 300), rng.binomial(3, .6, 300)
    tables = {"good": np.stack([good, gold, gold], 1), "same": np.stack([good, gold, gold], 1), "bad": np.stack([bad, gold, gold], 1)}
    d = a.resample(tables, 500)
    assert (d["good"] == d["same"]).all() and a.p_value(d["good"] - d["same"]) == 1.0
    assert a.p_value(d["good"] - d["bad"]) == 2 / 501 and abs(d["good"].mean() - good.sum() / 900) < .01


def test_holm():
    assert [round(p, 3) for p in a.holm([.01, .04, .03])] == [.03, .06, .06] and a.holm([.6, .9]) == [1.0, 1.0] and a.holm([]) == []


def test_the_limit_is_the_best_one_and_the_lowest_of_equals():
    records = [rec(1, [(0, 5, "PERSON", None)])]
    best, tried = a.choose(records, lambda x: [[s for s in (span(0, 5, "PERSON", .92), span(6, 9, "PERSON", .6)) if s["score"] >= x]])
    assert best == .7 and tried["0.99"] == 0.0 and tried["0.9"] == 1.0


def test_simple_passwords_are_left_out_as_in_the_final_test():
    text = "my password is 123456, call 0774829163"
    assert [d.label for d in a.regex_candidates(text)] == ["PHONE"] and "PASSWORD" in [d.label for d in a.detect(text, 0)]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(failed))
