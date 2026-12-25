"""Tests for the shortcut check (src/ner/shortcut.py). Run with `python tests/test_shortcut.py`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ner import shortcut  # noqa: E402

VALUE, NUMBER = "0774829163", "0759918664"


def rec(i, text, spans=(), number=None):
    r = {"id": f"r{i}", "text": text, "language": {"primary": "en"}, "ext": {"variety": "si-en"}, "tags": [],
         "spans": [{"start": text.index(v), "end": text.index(v) + len(v), "label": k} for v, k in spans]}
    if number:
        a = text.index(number)
        r.update(tags=["hard_negative"], distractors=[{"start": a, "end": a + len(number)}])
        r["ext"]["distractor_kind"] = "tracking_number"
    return r


RECORDS = [rec(1, f"Please update the form. My phone number is {VALUE}. Thanks", [(VALUE, "PHONE")]),
           rec(2, f"What is the weather? courier note {NUMBER}.", number=NUMBER)]


def test_positions_point_at_the_values():
    for name, build in shortcut.TESTS.items():
        cases = build(RECORDS, 4)
        assert cases, name
        for c in cases:
            assert all(c["text"][s:e] == VALUE for s, e, _ in c["gold"]), (name, c)
            assert c["number"] is None or c["text"][slice(*c["number"])] == NUMBER, (name, c)


def test_negative_is_split_at_its_clause():
    assert shortcut.split_negative(RECORDS[1])[:2] == ("What is the weather?", f"courier note {NUMBER}.")


def test_run_counts_flags_and_finds():
    class Tagger:
        def __init__(self, wanted):
            self.wanted = wanted

        def batch(self, texts, size):
            return [[{"start": t.index(v), "end": t.index(v) + 10, "label": "PHONE"} for v in self.wanted if v in t]
                    for t in texts]
    cases = shortcut.lookalike_in_pii(RECORDS, 4)
    good, bad = shortcut.run(Tagger([VALUE]), cases), shortcut.run(Tagger([NUMBER]), cases)
    assert (good["lookalikes"]["flagged"], good["pii"]["found_exactly"]) == (0, 1)
    assert (bad["lookalikes"]["flagged"], bad["pii"]["found_exactly"]) == (1, 0)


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
