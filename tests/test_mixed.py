"""Tests for the mixed records (src/sl_gen/mixed.py). Run with `python tests/test_mixed.py`."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pii_data.record import validate_record  # noqa: E402
from src.sl_gen import mixed, negatives, wordings  # noqa: E402

SIZES = dict.fromkeys(mixed.SIZES["train"], 14)


def records(split):
    out = []
    for i in range(12):
        phone, name = f"07748291{i:02d}", f"Kamal{chr(97 + i)}"
        text = f"Hello {name}\nPlease check the form\nMy phone number is {phone}."
        base = {"schema_version": "1.2", "label_set": "v1", "domain": "other", "split": split, "validation": {"status": "auto_passed"},
                "language": {"primary": "si", "langs": ["si", "en"], "scripts": ["Latn"], "code_mixed": True, "romanized": True}}
        spans = [{"start": text.index(v), "end": text.index(v) + len(v), "label": k, "subtype": None, "value": v}
                 for v, k in ((name, "PERSON"), (phone, "PHONE"))]
        out.append({**base, "id": f"t:si:p{i}", "text": text, "spans": spans, "distractors": [], "tags": [], "group": f"p{i}",
                    "origin": {"method": "original", "license": "A"}, "ext": {"variety": "si-rom"}})
        text = f"What is the weather in place {chr(97 + i)}? order note 0759918{i:03d}."
        out.append({**base, "id": f"t:si:n{i}", "text": text, "spans": [], "tags": ["hard_negative"], "group": f"n{i}",
                    "distractors": [{"start": text.index("0759"), "end": text.index("0759") + 10, "kind": "reference_number"}],
                    "origin": {"method": "original", "license": "B"}, "ext": {"variety": "si-rom", "distractor_kind": "tracking_number"}})
    return out


def test_every_kind_is_valid_and_holds_what_its_name_says():
    recs = mixed.build(records("train"), "train", SIZES)
    assert {r["ext"]["mix"] for r in recs} == set(SIZES)
    for r in recs:
        assert validate_record(r) == [], r["id"]
        mix = r["ext"]["mix"]
        assert bool(r["spans"]) == ("pii" in mix.split("_") and mix != "long_without_pii"), r["id"]
        assert bool(r["distractors"]) == (mix in ("lookalike_in_pii", "pii_with_lookalike", "long_without_pii")), r["id"]
        assert "hard_negative" not in r["tags"]
        assert "0759918" not in r["text"], "the old look-alike clause must be cut off"


def test_no_label_is_lost():
    source = {r["id"]: r for r in records("train")}
    for r in mixed.build(list(source.values()), "train", SIZES):
        if r["ext"]["mix"] == "lookalike_in_pii":
            assert [s["value"] for s in r["spans"]] == [s["value"] for s in source[r["ext"]["mixed_from"][0]]["spans"]]


def test_wordings_stay_on_their_side():
    clause = lambda r: r["text"][max(0, r["distractors"][0]["start"] - 60):r["distractors"][0]["end"] + 60]  # noqa: E731
    for r in mixed.build(records("train"), "train", SIZES):
        assert not r["distractors"] or not wordings.HELDOUT_WORDS.search(clause(r)), r["text"]
    for r in mixed.build(records("dev"), "validate", SIZES):
        if r["distractors"]:
            pre = negatives.HELDOUT[r["ext"]["distractor_kind"]]["si-rom"].split("{X}")[0]
            assert r["text"][:r["distractors"][0]["start"]].endswith(pre)


def test_same_seed_gives_the_same_records_and_splits_do_not_mix():
    a, b = (mixed.build(records("train"), "train", SIZES) for _ in range(2))
    assert [r["text"] for r in a] == [r["text"] for r in b]
    try:
        mixed.build(records("train") + records("test"), "train", SIZES)
    except ValueError:
        return
    raise AssertionError("records of the test split were accepted for train")


def test_text_is_never_put_inside_a_value():
    text = "Address: No 5\nGalle Road\nend"
    host = {"text": text, "spans": [{"start": 9, "end": 24, "label": "ADDRESS", "value": text[9:24]}]}
    for seed in range(60):
        (new, spans, _), _ = mixed.place(host, ("extra", [], []), random.Random(seed))
        assert new[spans[0]["start"]:spans[0]["end"]] == text[9:24]


def test_a_lookalike_prompt_that_names_a_person_is_not_used():
    recs = records("train")
    neg = next(r for r in recs if r["distractors"])
    neg["spans"] = [{"start": 0, "end": 4, "label": "PERSON", "subtype": None, "value": neg["text"][:4]}]
    out = mixed.build(recs, "train", {k: 12 for k in mixed.SIZES["train"]})
    assert out and not any(neg["id"] in r["ext"]["mixed_from"] for r in out)


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().copy().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, repr(e))
    print(f"{failed} failed")
    sys.exit(bool(failed))
