"""Tests for the extra training wordings (src/sl_gen/wordings.py). Run with `python tests/test_wordings.py`."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sl_gen import negatives, wordings  # noqa: E402


def test_list_is_complete_and_clean():
    rows = wordings.load()
    assert 7 * 6 <= len(rows) <= 7 * 6 * wordings.PER_SLOT
    assert wordings.problems(rows) == []


def test_heldout_words_are_caught():
    """Every held-out wording must trip the filter, or it could not protect the test split."""
    for kind, table in negatives.HELDOUT.items():
        for variety, text in table.items():
            assert wordings.HELDOUT_WORDS.search(text), (kind, variety)


def test_bad_rows_are_reported():
    rows = wordings.load()
    for change, word in (({"text": "courier {X}"}, "held-out"), ({"text": "no number"}, "exactly one")):
        bad = wordings.problems([{**rows[0], **change}, *rows[1:]])
        assert any(word in b for b in bad), bad


def test_every_wording_makes_a_valid_record():
    for r in wordings.load():
        base = {"si": "අද හොඳ දවසක්", "ta": "இன்று நல்ல நாள்"}.get(r["variety"][:2], "")
        if r["variety"].endswith("rom"):
            base = "ada honda dawasak"
        group = next(f"t:{i}" for i in range(99) if not negatives.is_heldout(f"t:{i}"))
        rec = negatives.make(group, base, {"dataset": "test", "license": "MIT"}, r["variety"], random.Random(1),
                             clauses={r["kind"]: {r["variety"]: r["text"]}})
        assert rec, r["id"]
        d = rec["distractors"][0]
        assert rec["text"].endswith(r["text"].replace("{X}", rec["text"][d["start"]:d["end"]])), r["id"]


def test_answers_are_applied():
    rows = wordings.load()[:4]
    new, n = wordings.apply_review(rows, [{"id": rows[0]["id"], "verdict": "ok", "text": rows[0]["text"]},
                                          {"id": rows[1]["id"], "verdict": "fix", "text": " better {X}. "},
                                          {"id": rows[2]["id"], "verdict": "remove", "text": ""}])
    assert [r["id"] for r in new] == [rows[0]["id"], rows[1]["id"], rows[3]["id"]]
    assert new[0]["needs_review"] == new[1]["needs_review"] == "no" and new[1]["text"] == "better {X}."
    assert new[2] == rows[3] and n["no_answer"] == 1
    try:
        wordings.apply_review(rows, [{"id": "nope", "verdict": "ok", "text": ""}])
    except ValueError:
        return
    raise AssertionError("unknown id accepted")


def test_only_accepted_wordings_are_used():
    rows = [{**r, "needs_review": "yes"} for r in wordings.load()]
    assert wordings.accepted(rows) == {}
    rows[0]["needs_review"] = "no"
    assert list(wordings.accepted(rows).values()) == [[rows[0]]]


def test_swapping_keeps_the_number_and_base_text():
    group = next(f"t:{i}" for i in range(99) if not negatives.is_heldout(f"t:{i}"))
    old = negatives.make(group, "අද හොඳ දවසක්", {"dataset": "test", "license": "MIT"}, "si", random.Random(3))
    row = next(r for r in wordings.load() if r["kind"] == old["ext"]["distractor_kind"] and r["variety"] == "si")
    new = negatives._swap_clause(old, negatives.CLAUSES, row)
    value = lambda r: r["text"][r["distractors"][0]["start"]:r["distractors"][0]["end"]]  # noqa: E731
    assert value(new) == value(old) and new["text"] != old["text"] and new["text"].startswith("අද හොඳ දවසක්. ")
    assert new["ext"]["clause_set"] == "train" and not new["origin"]["template_id"].endswith("heldout")


def test_review_page_has_every_row():
    rows = wordings.load()
    page = wordings.render(rows)
    assert all(f'data-id="{r["id"]}"' in page for r in rows)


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
