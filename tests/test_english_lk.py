"""Tests for the English prompts with Sri Lankan details and the comparison of two models (no model, no data files).
Run: python tests/test_english_lk.py"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detect import compare_models as c  # noqa: E402
from src.detect.regex_engine import detect  # noqa: E402
from src.pii_data.record import validate_record  # noqa: E402
from src.sl_gen import english_lk as e  # noqa: E402

PROMPTS = [{"id": f"wildchat:en:{i}", "text": f"Please write a short note about topic {w} for me", "domain": "chat_prompt",
            "origin": {"dataset": "x", "source_id": str(i), "license": "ODC-BY"}} for i, w in enumerate(("tea", "rain", "maths", "cricket"))]
SIZES = {"document": 0, "direct": 60, "direct_after_prompt": 40, "lookalike": 28, "lookalike_in_pii": 6}


def made(split):
    chat = [(PROMPTS[0], {"text": "Mail {PERSON_1} at {EMAIL_1}", "slots": {
        "{PERSON_1}": {"label": "PERSON", "subtype": None, "entity": "p1", "part": "full", "original": ""},
        "{EMAIL_1}": {"label": "EMAIL", "subtype": None, "entity": "primary", "part": "full", "original": ""}}})]
    return e.Builder(split, PROMPTS, chat, []).build(SIZES)


def test_records_are_valid_and_values_are_sri_lankan():
    rows = made("train")
    assert len(rows) > 120 and all(validate_record(r) == [] for r in rows)
    assert all(r["text"][s["start"]:s["end"]] == s["value"] for r in rows for s in r["spans"])
    nics = [(r["text"], s) for r in rows for s in r["spans"] if s["label"] == "ID_NUMBER" and s["subtype"].startswith("NIC")]
    assert nics and all(any(d.start == s["start"] and d.label == "ID_NUMBER" for d in detect(t, 0)) for t, s in nics)
    phones = [(r["text"], s) for r in rows for s in r["spans"] if s["label"] == "PHONE"]
    assert phones and all(any((d.start, d.end) == (s["start"], s["end"]) for d in detect(t, 0)) for t, s in phones)


def test_simple_and_strong_passwords():
    values = [s["value"] for r in made("train") for s in r["spans"] if s["label"] == "PASSWORD"]
    assert any(v.isalnum() for v in values) and any(not v.isalnum() for v in values)
    assert not set(e.SIMPLE_WORDS["train"]) & set(e.SIMPLE_WORDS["heldout"])


def test_lookalikes_are_not_labelled():
    rows = [r for r in made("train") if r["distractors"]]
    assert {r["ext"]["mix"] for r in rows} == {"lookalike", "lookalike_in_pii"}
    for r in rows:
        d = r["distractors"][0]
        assert not any(s["start"] < d["end"] and d["start"] < s["end"] for s in r["spans"])
        assert bool(r["spans"]) == (r["ext"]["mix"] == "lookalike_in_pii") and ("hard_negative" in r["tags"]) != bool(r["spans"])


def test_validate_and_test_use_other_wordings_and_names():
    assert not set(e.SENTENCES["train"]) & set(e.SENTENCES["heldout"])
    for kind, wordings in e.LOOKALIKES["train"].items():
        assert not set(wordings) & set(e.LOOKALIKES["heldout"][kind])
    names = {s: {x["value"].split()[-1] for r in made(s) for x in r["spans"] if x["label"] == "PERSON" and " " in x["value"]} for s in ("train", "test")}
    assert names["train"] and names["test"] and not names["train"] & names["test"]


def test_the_same_seed_gives_the_same_prompts():
    assert [r["text"] for r in made("dev")] == [r["text"] for r in made("dev")]


def test_american_words_become_local():
    assert e.localise("{LOCATION_1}, OH 44128, SSN {ID_NUMBER_1}") == "{LOCATION_1} 44128, NIC {ID_NUMBER_1}"
    assert e.localise("Driver's License of {PERSON_1} from {LOCATION_2}, Ohio") == "driving licence of {PERSON_1} from {LOCATION_2}"
    assert e.localise("Social Security Number: {ID_NUMBER_1}") == "NIC number: {ID_NUMBER_1}"


def test_only_english_prompts():
    assert e.is_english("Write a letter to my landlord about the broken door") and e.is_english("what is the capital of peru?")
    assert not e.is_english("ответь на письмо: Hello my friend, how are you?") and not e.is_english("Haz un resumen del texto")


def test_prompts_with_unlabelled_names():
    with tempfile.TemporaryDirectory() as d:
        rows = [{"id": "a", "names": ["Clemson"]}, {"id": "b", "names": ["Clemson", "Lee"]}, {"id": "d", "names": []}]
        (Path(d) / "names.m.part1of2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (Path(d) / "names.m.part2of2.jsonl").write_text(json.dumps({"id": "c", "names": ["Ann"]}) + "\n", encoding="utf-8")
        assert e.with_names(Path(d)) == {"train": {"a", "b", "c"}, "held_out": {"b", "c"}, "searched": {"a", "b", "c", "d"}}


def _scores(sl=.963, mixed=.97, lk=.80, en=.78, flagged=20):
    base = {"clean": 500, "clean_flagged": flagged}
    return {"validate": {**base, "f1": sl}, "validate_mixed": {**base, "f1": mixed}, "english_lk_validate": {**base, "f1": lk}, "english_validate": {**base, "f1": en}}


def test_the_new_model_is_used_only_when_sri_lankan_prompts_do_not_pay():
    old = _scores()
    assert c.decide(old, _scores(sl=.960, lk=.90, en=.88)) == (True, []), "0.003 less is allowed"
    assert not c.decide(old, _scores(sl=.9599, lk=.95, en=.95))[0]
    assert not c.decide(old, _scores(mixed=.96, lk=.95, en=.95))[0]
    assert c.decide(old, _scores(lk=.9, flagged=25))[0] and not c.decide(old, _scores(lk=.9, flagged=26))[0]
    assert not c.decide(old, _scores(lk=.81))[0] and not c.decide(old, _scores(lk=.95, en=.77))[0]


def test_measure():
    r = {"spans": [{"start": 0, "end": 5, "label": "PERSON"}]}
    m = c.measure([r, {"spans": []}, {"spans": []}], [[{"start": 0, "end": 5, "label": "PERSON"}], [{"start": 1, "end": 3, "label": "DOB"}], []])
    assert (m["f1"], m["precision"], m["recall"], m["clean"], m["clean_flagged"]) == (.6667, .5, 1.0, 2, 1)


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
