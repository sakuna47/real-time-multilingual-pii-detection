"""Tests for the agreement check between native speakers. Run: python tests/test_agreement.py"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validate import agreement as ag  # noqa: E402
from src.validate.label_review import WITH_PII, fingerprint, render  # noqa: E402

TEXT = "mama Kamal Perera, call 0774829163 now"
NAME, PHONE = [5, 17, "PERSON"], [24, 34, "PHONE"]


def rec(i, spans=(NAME, PHONE), dataset="x/WildChat-1M", variety="si"):
    return {"id": f"w:si:{i}", "text": TEXT, "spans": [{"start": s, "end": e, "label": k, "subtype": None} for s, e, k in spans],
            "origin": {"dataset": dataset}, "ext": {"variety": variety}, "distractors": [{"start": 24, "end": 34}]}


def answers(code, per_prompt, end="ok"):
    return {"sheet": "agreement_sinhala", "annotator": code, "agreed": [True] * 4,
            "records": {f"w:si:{i}": {"end": end, "labels": x, "note": "", "fingerprint": fingerprint(rec(i))} for i, x in enumerate(per_prompt)}}


def test_kappa_matches_a_textbook_example():
    # 50 items, both yes 20, both no 15, 5 and 10 different: observed .70, chance .50, kappa .40
    assert abs(ag.kappa(Counter({("y", "y"): 20, ("y", "n"): 5, ("n", "y"): 10, ("n", "n"): 15})) - .4) < 1e-9
    assert ag.kappa(Counter({("y", "y"): 5, ("n", "n"): 5})) == 1
    assert ag.kappa(Counter({("n", "n"): 5})) is None and ag.kappa(Counter()) is None


def test_words_get_the_type_that_covers_them():
    assert ag.word_types(TEXT, [NAME, PHONE]) == ["none", "PERSON", "PERSON", "none", "PHONE", "none"]
    assert ag.word_types("Kamalta", [[0, 5, "PERSON"]]) == ["PERSON"]


def test_identical_answers_and_different_answers():
    texts = {str(i): TEXT for i in range(4)}
    a = {str(i): [NAME, PHONE] for i in range(4)}
    same = ag.compare(texts, a, a, 50)
    assert same["kappa"] == 1 and same["labels_f1"] == 1 and same["prompts_identical"] == 4 and same["kappa_95"] == [1, 1]
    b = {**a, "0": [NAME], "1": [NAME, [24, 34, "NIC"]]}
    diff = ag.compare(texts, a, b, 50)
    assert diff["kappa"] < 1 and diff["kappa_95"][0] < diff["kappa"] and diff["prompts_identical"] == 2
    assert diff["kappa_by_type"]["PERSON"] == 1 and diff["kappa_by_type"]["PHONE"] < 1


def test_report_uses_only_prompts_both_finished():
    records = {r["id"]: r for r in map(rec, range(3))}
    a, b = answers("a1", [[NAME, PHONE]] * 3), answers("a3", [[NAME, PHONE], [NAME], [NAME, PHONE]])
    b["records"]["w:si:2"]["end"] = "unsure"
    r = ag.report([a, b], records)["agreement_sinhala"]
    pair = r["between_people"]["a1 and a3"]
    assert pair["prompts"] == 2 and pair["different"] == ["w:si:1"]
    assert r["person_and_our_labels"]["a1"]["kappa"] == 1 and r["answers"]["a3"] == {"ok": 2, "unsure": 1}
    try:
        ag.report([a, a], records)
        raise AssertionError("the same code twice must be refused")
    except ValueError:
        pass


def test_page_gives_nothing_away():
    page = render("agreement_sinhala", [rec(0)], "a3", ag.INSTRUCTIONS)
    sheet = json.JSONDecoder().raw_decode(page[page.index("const SHEET = ") + 14:])[0]
    assert sheet["blind"] and sheet["records"][0]["labels"] == [] and sheet["records"][0]["looks"] == []
    assert "Orange" not in page and "Labels are right now" not in page and page.count('type="checkbox"') == 4
    assert "Labels are right now" in render("sinhala", [rec(0)], "a1")                    # the review page is as before


def test_prompts_may_be_passed_on():
    rows = [{**rec(i, () if i % 4 == 0 else (NAME,), "ai4privacy/open" if i % 5 == 0 else "x/y", v), "id": f"w:{v}:{i}"}
            for v in ("si", "si-en", "si-rom") for i in range(3 * WITH_PII)]
    got = ag.chosen(rows, "sinhala")
    assert len(got) == ag.PROMPTS and not any("ai4privacy" in r["origin"]["dataset"] for r in got)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    sys.exit(1 if failed else 0)
