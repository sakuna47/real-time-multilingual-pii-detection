"""Tests for the test-set label review: sampling, page and import. Run: python tests/test_label_review.py"""

import copy
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pii_data.record import iter_jsonl, validate_record  # noqa: E402
from src.validate import label_apply as la  # noqa: E402
from src.validate import label_review as lr  # noqa: E402


def rec(i=0, text="mama Kamal, call 0774829163", spans=((5, 10, "PERSON"), (17, 27, "PHONE")), variety="si-rom", dataset="x/WildChat-1M"):
    return {"schema_version": "1.2", "id": f"wildchat-tr:si:{i}", "text": text, "label_set": "v2",
            "spans": [{"start": s, "end": e, "label": k, "subtype": None, "value": text[s:e], "entity_id": "p1", "source_labels": ["X"]} for s, e, k in spans],
            "language": {"primary": "si", "langs": ["si"], "scripts": ["Latn"], "code_mixed": False, "romanized": True},
            "domain": "chat_prompt", "origin": {"method": "translated_placeholder", "dataset": dataset},
            "validation": {"status": "auto_passed", "checks": {}}, "distractors": [], "split": "test", "group": f"g{i}", "tags": [],
            "ext": {"variety": variety}}


def answer(r, labels, end="ok", who="a1"):
    return {"sheet": "sinhala", "annotator": who, "records": {r["id"]: {"end": end, "labels": labels, "note": "", "fingerprint": lr.fingerprint(r)}}}


def fails(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def test_sample_is_stable_and_fair():
    rows = [rec(i, variety=v, spans=((5, 10, "PERSON"),) if i % 2 else (), dataset="ai4privacy/x" if i % 9 == 0 else "x/y")
            for v in ("si", "ta") for i in range(300)]
    for i, r in enumerate(rows):
        r["id"] = f"a:si:{i}"
    a, b = lr.sample(rows, ("si",)), lr.sample(rows[::-1], ("si",))
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert sum(bool(r["spans"]) for r in a) == lr.WITH_PII and len(a) == lr.WITH_PII + lr.WITHOUT_PII
    assert not any("ai4privacy" in r["origin"]["dataset"] for r in lr.sample(rows, ("ta",), ai4privacy=False))


def test_page_holds_the_prompt_safely_and_chooses_nothing():
    r = rec(text="</script><b>Kamal</b>", spans=((12, 17, "PERSON"),))
    page = lr.render("sinhala", [r], "a1")
    assert page.count("</script>") == 1 and "aria-pressed" not in page.split("<main>")[1].split("<script>")[0]
    assert all(f'data-type="{t}"' in page for t in lr.TYPES)


def test_unchanged_label_is_kept_and_moved_edges_keep_the_owner():
    r = rec()
    assert la.corrected(r, [[5, 10, "PERSON"], [17, 27, "PHONE"]]) == r["spans"]
    s = la.corrected(r, [[5, 9, "PERSON"]])[0]
    assert (s["value"], s["entity_id"], s["source_labels"]) == ("Kama", "p1", ["X", la.MARK])


def test_new_labels_get_the_right_subtype():
    kinds = {"NIC": [("199512345678", "NIC_NEW"), ("951234567V", "NIC_OLD")], "CREDIT_CARD": [("123", "CVV"), ("4111 1111 1111 1111", "NUMBER")],
             "VEHICLE_NUMBER": [("CAB-1234", "PLATE"), ("JTDBR32E720123456", "CHASSIS")]}
    for kind, cases in kinds.items():
        for value, sub in cases:
            r = rec(text=value, spans=())
            r["spans"] = la.corrected(r, [[0, len(value), kind]])
            assert r["spans"][0]["subtype"] == sub and lr.type_of(r["spans"][0]) == kind
            assert not validate_record(r), validate_record(r)


def test_quality_counts_against_the_person():
    r = rec()
    q = la.quality([answer(r, [[5, 10, "PERSON"], [0, 4, "USERNAME"]])], {r["id"]: r})
    assert (q["labels"]["tp"], q["labels"]["fp"], q["labels"]["fn"]) == (1, 1, 1)
    assert q["prompts_changed"] == 1 and q["by_type"]["PHONE"]["fp"] == 1
    assert la.quality([answer(r, [], "unsure")], {r["id"]: r})["share_changed"] is None


def test_agreement_between_two_people():
    r = rec()
    a, b = answer(r, [[5, 10, "PERSON"], [17, 27, "PHONE"]]), answer(r, [[5, 10, "PERSON"]], who="a2")
    assert la.agreement(a, a)["f1"] == 1.0 and la.agreement(a, b)["f1"] == 0.6667
    assert la.agreement(a, answer(r, [], "broken", "a2")) is None


def test_answers_for_another_version_or_damaged_answers_are_refused():
    r = rec()
    a = answer(r, [[5, 10, "PERSON"]])
    la.check(a, {r["id"]: r})
    changed = copy.deepcopy(r)
    changed["spans"].pop()
    assert fails(la.check, a, {r["id"]: changed}) and fails(la.check, a, {})
    assert fails(la.check, answer(r, [[5, 999, "PERSON"]]), {r["id"]: r}) and fails(la.check, answer(r, [], ""), {r["id"]: r})


def test_write_corrects_verifies_and_rejects():
    rows = [rec(0), rec(1), rec(2), rec(3)]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        answers = [answer(rows[0], [[5, 10, "PERSON"]]), answer(rows[1], [], "broken"), answer(rows[2], [], "unsure"),
                   answer(rows[0], [], who="a2")]                                      # the first file decides
        stats = la.write(Path(d), answers, "2026-12-27")
        got = list(iter_jsonl(p))
        assert [r["validation"]["status"] for r in got] == ["human_verified", "human_rejected", "auto_passed", "auto_passed"]
        assert [s["label"] for s in got[0]["spans"]] == ["PERSON"] and got[0]["validation"]["human"][0]["edited"]
        assert got[3] == rows[3] and stats["files_changed"] == 1
        before = p.read_bytes()
        assert fails(la.write, Path(d), [answer(rec(9), [])], "2026-12-27") and p.read_bytes() == before


def test_rulings_never_change_a_persons_answer():
    r, other = rec(0), rec(1)
    rule = {r["id"]: {"fingerprint": lr.fingerprint(r), "labels": [[5, 10, "PERSON"]], "reason": "a rule"}}
    raw = [answer(r, []), answer(other, [])]
    before = copy.deepcopy(raw)
    info = la.against_rulings(raw, rule)
    assert raw == before and info["answered"] == 1
    assert info["person_chose_otherwise"][0]["person"] == [] and info["person_chose_otherwise"][0]["ruling"] == [[5, 10, "PERSON"]]
    assert not la.against_rulings([answer(r, [[5, 10, "PERSON"]])], rule)["person_chose_otherwise"]
    assert la.against_rulings([answer(other, [])], rule)["not_answered"] == [r["id"]]
    assert fails(la.check_rulings, {r["id"]: {**rule[r["id"]], "fingerprint": "old"}}, {r["id"]: r})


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
