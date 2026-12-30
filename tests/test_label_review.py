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
from src.validate import refresh_test as rt  # noqa: E402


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


def test_second_file_of_the_same_person_adds_only_what_is_new():
    a, b = rec(1), rec(2)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in (a, b)), encoding="utf-8")
        same = [[5, 10, "PERSON"], [17, 27, "PHONE"]]
        first, both = answer(a, same), answer(a, same)
        both["records"] |= answer(b, same)["records"]
        la.write(Path(d), [first], "2026-12-30")
        stats = la.write(Path(d), [both], "2026-12-31")
        rows = list(iter_jsonl(path))
        assert stats["human_verified"] == 1 and stats["already_there"] == 1, stats
        assert [len(r["validation"]["human"]) for r in rows] == [1, 1]
        assert la.write(Path(d), [{**both, "annotator": "a9"}], "2026-12-31")["human_verified"] == 2, "another person is added"


def test_ruling_of_a_prompt_that_was_already_corrected_is_left_out():
    r = rec(1)
    assert not la.applied(r, {"fingerprint": "old"}) and not la.applied(None, {"fingerprint": "old"})
    r["validation"]["status"] = "human_verified"
    assert la.applied(r, {"fingerprint": "old"}) and not la.applied(r, {"fingerprint": lr.fingerprint(r)})


def _mix(i, *parts, text="x 0774829163", spans=((2, 12, "PHONE"),)):
    m = rec(i, text, spans)
    return {**m, "id": f"mix:si:{i}", "ext": {**m["ext"], "mixed_from": [p["id"] for p in parts]}}


def test_refresh_changes_a_type_in_test_and_in_the_mixed_prompt():
    a, b = rec(1), rec(2)
    new = copy.deepcopy(a)
    new["spans"][1]["label"] = "BANK_ACCOUNT"
    new["validation"]["status"] = "human_verified"
    test, mixed, stats = rt.refresh([a, b], [_mix(1, a), _mix(2, b)], {a["id"]: new, b["id"]: b})
    assert [s["label"] for s in test[0]["spans"]] == ["PERSON", "BANK_ACCOUNT"] and test[1] == b and test[0]["split"] == "test"
    assert [m["spans"][0]["label"] for m in mixed] == ["BANK_ACCOUNT", "PHONE"] and stats["mixed_changed"] == ["mix:si:1"]
    assert a["spans"][1]["label"] == "PHONE", "the input was changed"


def test_refresh_drops_rejected_and_stops_at_what_it_cannot_do():
    a, b = rec(1), rec(2)
    bad = {**copy.deepcopy(a), "validation": {"status": "human_rejected"}}
    test, mixed, _ = rt.refresh([a, b], [_mix(1, a), _mix(2, b)], {a["id"]: bad, b["id"]: b})
    assert [r["id"] for r in test] == [b["id"]] and [m["id"] for m in mixed] == ["mix:si:2"]
    fewer = {**copy.deepcopy(a), "spans": a["spans"][:1]}
    assert fails(rt.refresh, [a], [_mix(1, a)], {a["id"]: fewer}) and rt.refresh([a, b], [_mix(2, b)], {a["id"]: fewer, b["id"]: b})[2]["test_labels_changed"] == [a["id"]]
    assert fails(rt.refresh, [a], [], {a["id"]: {**a, "text": "another text 0774829163xxxxx"}})


def test_scoring_is_refused_until_the_test_files_are_frozen():
    def refused():
        try:
            rt.require_frozen("test_mixed")
        except SystemExit:
            return True
        return False
    old = rt.data_root
    with tempfile.TemporaryDirectory() as d:
        rt.data_root = lambda: Path(d)
        try:
            for f in (rt.TEST, rt.MIXED):
                (Path(d) / "splits" / f).parent.mkdir(parents=True)
                (Path(d) / "splits" / f).write_text("a", encoding="utf-8")
            assert refused() and rt.require_frozen("validate") is None
            frozen = Path(d) / "splits" / "test_freeze.json"
            frozen.write_text(json.dumps({"sha256": rt.digests(Path(d) / "splits")}), encoding="utf-8")
            assert not refused()
            (Path(d) / "splits" / rt.TEST).write_text("b", encoding="utf-8")
            assert refused(), "a changed test file was accepted"
        finally:
            rt.data_root = old


def test_interval_of_f1_draws_whole_groups():
    from src.detect.final_test import interval
    rows = [{**rec(i), "group": f"g{i // 2}"} for i in range(40)]
    right = [[{"start": 5, "end": 10, "label": "PERSON"}, {"start": 17, "end": 27, "label": "PHONE"}] for _ in rows]
    assert interval(rows, right) == [1.0, 1.0] and interval(rows, [[] for _ in rows]) == [0.0, 0.0]
    half = [x if i % 4 < 2 else [] for i, x in enumerate(right)]
    low, high = interval(rows, half)
    assert low < 2 / 3 < high and interval(rows, half) == [low, high]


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
