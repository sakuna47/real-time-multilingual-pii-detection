"""Tests for the SHAP explanation, without the model. Run: python tests/test_explain.py"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detect import explain as x  # noqa: E402

TEXT = "please call 0774829163 now ok"
START = TEXT.index("0")


class Known(x.Explainer):
    """A model whose score is known: .5 for the number, .3 more if "call" is visible, .1 less if "now" is, 0 for other words."""

    def __init__(self):
        super().__init__(SimpleNamespace(tokenizer=SimpleNamespace(mask_token="<mask>")))
        self.seen = []

    def scores(self, items, kind):
        self.seen += items
        return [(.5 if re.search(r"\d", t[a:b]) else 0) + (.3 if "call" in t else 0) - (.1 if "now" in t else 0) + .1 for t, a, b in items]


def run(text=TEXT, start=START, end=START + 10, **kw):
    e = Known()
    return e(text, start, end, "PHONE", **kw), e


def near(a, b):
    return abs(a - b) < 1e-6


def test_shares_are_right_and_add_up():
    r, _ = run()
    share = {TEXT[w["start"]:w["end"]]: w["share"] for w in r["words"]}
    assert near(r["value"], .5) and near(share["call"], .3) and near(share["now"], -.1) and near(share["ok"], 0) and near(share["please"], 0)
    assert near(r["score"], r["base"] + r["value"] + sum(share.values()))
    assert near(r["value_only"], .6) and near(r["words_only"], .3) and near(r["score"], .8)


def test_the_value_stays_marked_whatever_is_hidden():
    _, e = run()
    assert all(t[a:b] in ("0774829163", "<mask>") for t, a, b in e.seen)
    assert len({t for t, _, _ in e.seen}) == len(e.seen), "the same text was run twice"


def test_offsets_after_an_emoji_and_in_a_long_text():
    text = "word " * 300 + "😀 call 0774829163 now " + "word " * 300
    at = text.index("0")
    r, e = run(text, at, at + 10)
    assert {text[w["start"]:w["end"]] for w in r["words"] if abs(w["share"]) > .01} == {"call", "now"}
    assert len(r["words"]) == x.NEAR and max(len(t.split()) for t, _, _ in e.seen) <= 2 * x.KEEP + 1


def test_players():
    text = "NIC eka 902483459Vට , mage nama"
    a = text.index("9")
    found = x.players(text, a, a + 10)
    assert [text[s:e] for s, e in found] == ["NIC", "eka", "902483459V", "mage", "nama"]          # not the ending ට, not the comma
    assert [text[s:e] for s, e in x.players(text, a, a + 10, 2)] == ["eka", "902483459V", "mage"]


def test_value_of_several_words_and_value_alone():
    r, _ = run("call Kamal 12 Perera", 5, 20)
    assert near(r["value"], .5) and len(r["words"]) == 1
    r, _ = run("0774829163", 0, 10)
    assert r["words"] == [] and near(r["value"], .5) and near(r["score"], .6)


def test_rules_need_no_shap():
    assert not x.can_explain(SimpleNamespace(layer="L1")) and x.can_explain(SimpleNamespace(layer="L1+L2")) and x.can_explain(SimpleNamespace(layer="L2"))


def test_study_takes_right_answers_mistakes_and_lookalikes():
    from src.detect import explain_study as st
    t = ["mage nama Kamal", "Lakshmi is a goddess", "courier 0774829163 ekata", "invoice 199512345678"]
    rec = lambda i, spans=(), other=(): {"id": str(i), "text": t[i], "spans": list(spans), "distractors": list(other), "language": {"primary": "si"}}  # noqa: E731
    records = [rec(0, [{"start": 10, "end": 15, "label": "PERSON"}]), rec(1), rec(2, (), [{"start": 8, "end": 18, "kind": "reference_number"}]),
               rec(3, (), [{"start": 8, "end": 20, "kind": "invoice_number"}])]
    said = {"0": [{"start": 10, "end": 15, "label": "PERSON", "score": 1.0}], "1": [{"start": 0, "end": 7, "label": "PERSON", "score": 1.0}], "2": [], "3": []}
    found = sorted((c["group"], c["type"], t[int(c["id"])][c["start"]:c["end"]]) for c in st.cases(records, said))
    assert found == [("correct", "PERSON", "Kamal"), ("lookalike", "NIC", "199512345678"), ("lookalike", "PHONE", "0774829163"), ("mistake", "PERSON", "Lakshmi")]


if __name__ == "__main__":
    try:
        import shap  # noqa: F401
    except ImportError:
        print("SKIP all: needs shap")
        sys.exit(0)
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
