"""Tests for the baseline comparison (no tool or model needed). Run: python tests/test_baselines.py"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detect import baselines as b  # noqa: E402
from src.detect.evaluate_merge import ALL_TYPES, gold_all  # noqa: E402


def span(s, e, k="PERSON", score=0.9):
    return {"start": s, "end": e, "label": k, "score": score}


def rec(i, *spans):
    return {"id": str(i), "text": "x" * 60, "spans": [{"start": s, "end": e, "label": k} for s, e, k in spans]}


def test_pieces_cover_the_whole_text_and_respect_the_limit():
    for text in ("kamal called me today " * 200, "නිමල් පෙරේරා මට කතා කළා\n" * 120, "a" * 5000, "அ" * 900, "short", ""):
        parts = b.pieces(text, 50)
        assert "".join(p for _, p in parts) == text and all(text[o:o + len(p)] == p for o, p in parts)
        assert all(len(b.WORD.findall(p)) <= 51 for _, p in parts)


def test_pieces_do_not_cut_a_word():
    text = "Sampath Perera " * 100
    assert all(p.strip().startswith(("Sampath", "Perera")) and p.strip().endswith(("Sampath", "Perera")) for _, p in b.pieces(text, 33))


def test_overlapping_answers_are_resolved():
    got = b.resolve([span(0, 10, score=.5), span(5, 12, "PHONE", .9), span(20, 25, "NIC", .7), span(20, 30, "PHONE", .7)])
    assert [(s["start"], s["end"], s["label"]) for s in got] == [(5, 12, "PHONE"), (20, 30, "PHONE")]


def test_overlap_score_counts_every_answer_once():
    assert b.matches([(0, 10, "PERSON")], [(0, 4, "PERSON"), (5, 10, "PERSON")]) == 1
    assert b.matches([(0, 4, "PERSON"), (5, 10, "PERSON")], [(0, 10, "PERSON")]) == 1
    assert b.matches([(0, 10, "PERSON")], [(0, 10, "PHONE"), (10, 12, "PERSON")]) == 0
    r = b.overlap([rec(1, (0, 10, "PERSON"), (20, 30, "PHONE"))], [[span(2, 8), span(40, 50, "PHONE")]], gold_all)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    r = b.overlap([rec(1, (0, 10, "PERSON"), (20, 30, "PHONE"))], [[span(2, 8), span(40, 50, "PHONE")]], gold_all, {"PERSON"})
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 0)


def test_limit_is_the_one_with_the_best_f1():
    rows = [rec(1, (0, 10, "PERSON")), rec(2)]
    assert b.best_limit(rows, {"1": [span(0, 10, score=.6)], "2": [span(0, 5, score=.45)]}, gold_all) == .5


def test_every_tool_maps_to_our_types():
    assert all(set(m.values()) <= set(ALL_TYPES) for m in b.MAPS.values())
    assert set(b.GLINER.values()) == set(ALL_TYPES)


def test_a_nic_named_as_another_id_counts():
    gold = b.one_id_type([(0, 10, "NIC"), (12, 20, "PHONE")])
    assert gold == [(0, 10, "ID_NUMBER"), (12, 20, "PHONE")]
    assert [s["label"] for s in b.renamed([span(0, 10, "NIC"), span(12, 20, "PHONE")])] == ["ID_NUMBER", "PHONE"]
    assert {s["label"] for s in b.renamed([span(0, 10, "NIC"), span(12, 20, "PHONE")], "PII")} == {"PII"}
    assert "ID_NUMBER" in b.one_id_types("presidio") and b.one_id_types("spacy") == {"PERSON", "LOCATION"}


def test_test_split_is_refused_until_it_is_frozen():
    from src.validate import refresh_test as rt
    old = rt.data_root
    with tempfile.TemporaryDirectory() as d:
        rt.data_root = lambda: Path(d)
        try:
            for call in (["run", "spacy", "test"], ["compare", "test_mixed", "--tools", "spacy"]):
                try:
                    b.main(call)
                except SystemExit as e:
                    assert "not frozen" in str(e), e
                    continue
                raise AssertionError(f"{call} was not refused")
        finally:
            rt.data_root = old


def test_an_interrupted_run_continues():
    rows, calls = [rec(i) for i in range(4)], []
    with tempfile.TemporaryDirectory() as d:
        old = b.answers_file, b.load_tool
        b.answers_file = lambda n, s, p="": Path(d) / f"{n}_{s}{p and '.part' + p.replace('/', 'of')}.jsonl"
        b.load_tool = lambda n: lambda t: calls.append(1) or [span(0, 3)]
        try:
            b.run("spacy", "validate", rows[:2])
            b.run("spacy", "validate", rows)
            for part in ("1/2", "2/2"):
                b.run("spacy", "validate_mixed", rows, part)
            b.run("spacy", "validate_mixed", rows)                                  # nothing left to do
            assert set(b.saved_answers("spacy", "validate_mixed")) == {"0", "1", "2", "3"} and len(b.saved_answers("spacy", "validate")) == 4
            got = [json.loads(x) for x in (Path(d) / "spacy_validate.jsonl").read_text(encoding="utf-8").splitlines()]
        finally:
            b.answers_file, b.load_tool = old
    assert len(calls) == 8 and [r["id"] for r in got] == ["0", "1", "2", "3"]


def test_sample_does_not_depend_on_the_order():
    rows = [rec(i) for i in range(50)]
    assert [r["id"] for r in b.pick(rows, 10)] == [r["id"] for r in b.pick(rows[::-1], 10)] and len(b.pick(rows, None)) == 50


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
