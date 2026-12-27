"""Tests for src/validate/find_names.py. Run: python tests/test_find_names.py"""

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["PII_DATA_ROOT"] = tempfile.mkdtemp(prefix="pii_test_")   # keep cache and logs out of the repo
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.mock import MockClient  # noqa: E402
from src.validate import find_names as fn  # noqa: E402
from src.validate import names_review as nr  # noqa: E402


def rec(i, text, spans=(), data="x/WildChat-1M"):
    return {"id": f"t:{i}", "text": text, "ext": {"variety": "si-en"}, "origin": {"dataset": data}, "distractors": [],
            "spans": [{"start": s, "end": e, "label": k, "value": text[s:e]} for s, e, k in spans]}


def test_names_are_found_as_whole_words():
    assert fn.locate("Ann met Annual Ann.", "Ann") == [(0, 3, True), (15, 18, True)]
    assert fn.locate("write to ann@x.lk or @ann or x_ann", "ann") == []
    text = "කමල්ට කියන්න"                                             # name + joined ending
    assert fn.locate(text, "කමල්") == [(0, 4, False)]
    assert fn.locate("ரமேஷை அழை", "ரமேஷ") == [(0, 5, False)]              # never cut before a vowel sign
    assert fn.locate("குமாருக்கு சொல்", "குமார்") == [(0, 6, False)]        # the ending replaced the last sign
    assert fn.locate("குமார் வந்தார்", "குமார்") == [(0, 6, True)]
    assert fn.locate("abc", "zzz") == []


def test_only_unlabelled_names_are_reported():
    r = rec(1, "Kamal Perera and Nimal Silva met Nimal", [(0, 12, "PERSON")])
    names = ["Kamal", "Nimal", "Nimal Silva", "Sunil"]
    found, stats = fn.missing(r, names)
    assert [(c["value"], c["start"]) for c in found] == [("Nimal Silva", 17), ("Nimal", 33)]
    assert stats["names not in the text"] == 1
    assert fn.known_found(r, names) == (1, 1) and fn.known_found(r, ["Nimal"]) == (0, 1)


def test_bad_answers_are_refused():
    assert fn.check("x", {"a": 1})[1] and fn.check("x", [1])[1]
    assert fn.check("x", [" Kamal ", "Kamal", ""]) == (["Kamal"], None)


def test_run_writes_candidates_and_changes_no_record():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rows = [rec(1, "Nimal called"), rec(2, "no name"), rec(3, "Sunil", data="nvidia/Nemotron-PII")]
        src = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        (d / "dev.jsonl").write_text(src, encoding="utf-8")
        def answer(req):
            texts = json.loads(req.messages[-1].content.split("PROMPTS:")[1])
            assert "Sunil" not in texts                                # Nemotron is skipped
            return json.dumps({"items": [["Nimal"] if "Nimal" in t else [] for t in texts]})
        rep = fn.run(["validate"], limit=None, dry_run=False, folder=d, out_dir=d / "out", client=MockClient(handler=answer))
        got = [json.loads(x) for x in (d / "out" / "validate.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [(c["id"], c["value"]) for c in got] == [("t:1", "Nimal")]
        assert rep["splits"]["validate"]["failed"] == [] and rep["splits"]["validate"]["prompts"] == 2
        assert (d / "dev.jsonl").read_text(encoding="utf-8") == src


def test_review_page_shows_names_and_reads_answers():
    r = rec(1, "Hi <Kamal> and Nimal", [(4, 9, "PERSON")])
    page = nr.render("validate", [r], {"t:1": fn.missing(r, ["Nimal"])[0]})
    assert '<button class="name" data-at="15-20" aria-pressed="true">Nimal</button>' in page
    assert "Hi &lt;<mark" in page and "<Kamal>" not in page              # prompt text can never become page code
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.csv"
        p.write_text("\ufeffid,start,end,value,verdict,annotator\nt:1,,,,checked,a1\nt:1,15,20,Nimal,no,a1\n", encoding="utf-8")
        assert [x["verdict"] for x in nr.read_decisions(p)] == ["checked", "no"]
        p.write_text("id,start,end,value,verdict\nt:1,,,,maybe\n", encoding="utf-8")
        try:
            nr.read_decisions(p)
            raise AssertionError("accepted an unknown verdict")
        except ValueError:
            pass


if __name__ == "__main__":
    failed = 0
    for name, f in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            f()
            print("PASS", name)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(failed))
