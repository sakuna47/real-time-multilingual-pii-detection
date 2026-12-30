"""Tests for the local service, offline and without the model. Run: python tests/test_backend.py"""

import importlib.util
import json
import logging
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import app as b  # noqa: E402
from src.detect.explain import Explainer  # noqa: E402
from src.detect.merge import Detector  # noqa: E402

EXTENSION = "chrome-extension://" + "a" * 32
TEXT = "mage nama Kamal, NIC eka 902483459V, call 0774829163"


class Names:
    """Stands in for XLM-R: marks the given words as names."""

    def __init__(self, *words):
        self.words, self.busy = words, False

    def __call__(self, text):
        assert not self.busy, "two at once"
        self.busy = True
        out = [{"start": i, "end": i + len(w), "label": "PERSON", "score": .999} for w in self.words if (i := text.find(w)) >= 0]
        self.busy = False
        return out


class Broken:
    def __call__(self, text):
        raise ValueError(text)


def client(tagger=None, **kw):
    return TestClient(b.create_app(Detector(tagger), **kw), base_url="http://127.0.0.1:8765")


def cut(text, span):
    """text.slice(start, end) in JavaScript."""
    return text.encode("utf-16-le")[2 * span[0]:2 * span[1]].decode("utf-16-le")


def ask(text, tagger=None, **body):
    r = client(tagger).post("/detect", json={"text": text, **body})
    assert r.status_code == 200, r.text
    return r.json()


def test_warning_and_masked_text():
    r = ask(TEXT, Names("Kamal"))
    assert r["level"] == "stop" and r["complete"] and not r["note"]
    assert r["masked"] == "mage nama [NAME_1], NIC eka [NIC_1], call [PHONE_1]"
    assert {i["mask"]: cut(TEXT, i["spans"][0]) for i in r["items"]} == {"[NAME_1]": "Kamal", "[NIC_1]": "902483459V", "[PHONE_1]": "0774829163"}


def test_the_masks_of_the_items_give_the_masked_text():
    t = "😀 Kamal, call 0774829163, phone 077 482 9163 [NAME_1] a@b.lk"
    r = ask(t, Names("Kamal"))
    units, out = t.encode("utf-16-le"), t
    for (start, end), tag in sorted(((s, i["mask"]) for i in r["items"] for s in i["spans"]), reverse=True):
        units = units[:2 * start] + tag.encode("utf-16-le") + units[2 * end:]
        out = units.decode("utf-16-le")
    assert out == r["masked"] == "😀 [NAME_2], call [PHONE_1], phone [PHONE_1] [NAME_1] [EMAIL_1]"


def test_offsets_fit_javascript_after_emojis():
    t = "😀👍🏽 call 0774829163 😀 a@b.lk"
    r = ask(t)
    assert sorted(cut(t, s) for i in r["items"] for s in i["spans"]) == ["0774829163", "a@b.lk"]


def test_offsets_for_text_that_is_not_nfc():
    name = "කෝමල"
    clean = f"මගේ නම {name}, café, call 0774829163"
    typed = unicodedata.normalize("NFD", clean)
    assert len(typed) > len(clean)
    r = ask(typed, Names(name))
    assert {cut(typed, i["spans"][0]) for i in r["items"]} == {unicodedata.normalize("NFD", name), "0774829163"}
    assert r["masked"] == unicodedata.normalize("NFD", "මගේ නම [NAME_1], café, call [PHONE_1]")


def test_parts_of_one_cluster_never_overlap():
    typed = unicodedata.normalize("NFD", "කෝ")                 # NFC: two characters, one cluster
    halves = lambda text: [{"start": 0, "end": 1, "label": "PERSON", "score": .999}, {"start": 1, "end": 2, "label": "PERSON", "score": .999}]
    found = b.find(Detector(halves), typed)
    assert found[0].end <= found[1].start and found[-1].end == len(typed)


def test_clean_and_empty_text():
    for t in ("", "   ", "How do I cook rice?"):
        r = ask(t, Names())
        assert r["level"] is None and r["items"] == [] and r["masked"] == t


def test_says_when_the_language_model_is_missing():
    r = ask("How do I cook rice?")
    assert not r["complete"] and "not checked" in r["note"]
    assert client().get("/health").json()["complete"] is False
    h = client(Names(), model="xlmr_b3").get("/health").json()
    assert h["complete"] and h["model"] == "xlmr_b3" and h["max_chars"] == b.MAX_CHARS


def test_values_only_as_asked():
    r = json.dumps(ask(TEXT, Names("Kamal")), ensure_ascii=False)
    assert not any(x in r for x in ("Kamal", "902483459", "0774829163", "1990", "decoded"))
    nic = next(i for i in ask(TEXT, personal=True)["items"] if i["type"] == "NIC")
    assert "1990" in nic["decoded"]


def test_the_language_changes_only_the_words():
    en, si = ask(TEXT, Names("Kamal"), personal=True), ask(TEXT, Names("Kamal"), personal=True, language="si")
    assert en == {**ask(TEXT, Names("Kamal"), personal=True, language="en"), "ms": en["ms"]}
    assert (en["masked"], en["level"], [i["mask"] for i in en["items"]]) == (si["masked"], si["level"], [i["mask"] for i in si["items"]])
    assert en["title"] != si["title"] and "1990-09-04" in si["items"][0]["decoded"] and "sex" not in si["items"][0]["decoded"]
    assert ask("rice", language="ta")["note"] not in ("", b.REGEX_ONLY)
    r = client().post("/detect", json={"text": "secret77", "language": "fr"})
    assert r.status_code == 422 and "secret77" not in r.text


def test_bad_requests_do_not_repeat_the_text():
    c = client()
    for r in (c.post("/detect", json={"txt": "secret77"}), c.post("/detect", json={"text": ["secret77"]}), c.post("/detect", content="secret77"),
              c.post("/detect", json={"text": "x", "personal": "secret77"})):
        assert r.status_code == 422 and "secret77" not in r.text and r.json()["message"]
    r = c.post("/detect", json={"text": "secret77" * b.MAX_CHARS})
    assert r.status_code == 413 and r.json()["error"] == "too_long" and "secret77" not in r.text
    assert c.post("/detect", json={"text": "x" * b.MAX_CHARS}).status_code == 200


def test_half_an_emoji_does_not_break_it():
    r = client().post("/detect", content=r'{"text": "\ud83d call 0774829163"}', headers={"content-type": "application/json"})
    assert r.status_code == 200 and r.json()["items"][0]["spans"] == [[7, 17]]


def test_errors_say_nothing_about_the_text():
    seen = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(handler.format(record))
    logging.getLogger().addHandler(handler)
    b.log.propagate = True
    try:
        r = client(Broken()).post("/detect", json={"text": "secret77"})
    finally:
        logging.getLogger().removeHandler(handler)
    assert r.status_code == 500 and r.json()["error"] == "failed" and "secret77" not in r.text
    assert any("ValueError" in s for s in seen) and not any("secret77" in s for s in seen)


def test_websites_are_refused_and_extensions_are_not():
    c, body = client(), {"text": "call 0774829163"}
    for site in ("https://example.com", "null", "http://127.0.0.1:8765", EXTENSION + ".example.com", "chrome-extension://x"):
        assert c.post("/detect", json=body, headers={"origin": site}).status_code == 403, site
        r = c.options("/detect", headers={"origin": site, "access-control-request-method": "POST"})
        assert "access-control-allow-origin" not in r.headers
    r = c.post("/detect", json=body, headers={"origin": EXTENSION})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == EXTENSION and r.headers["cache-control"] == "no-store"
    r = c.options("/detect", headers={"origin": EXTENSION, "access-control-request-method": "POST", "access-control-request-headers": "content-type"})
    assert r.status_code == 200
    one = client(origin=EXTENSION)
    assert one.get("/health", headers={"origin": EXTENSION}).status_code == 200
    assert one.get("/health", headers={"origin": "chrome-extension://" + "b" * 32}).status_code == 403


def test_other_host_names_are_refused():
    assert client().get("/health", headers={"host": "evil.example.com"}).status_code == 400
    assert client().get("/health", headers={"host": "localhost:8765"}).status_code == 200
    assert b.HOST == "127.0.0.1"


def test_no_pages_that_load_from_the_internet():
    assert all(client().get(p).status_code == 404 for p in ("/docs", "/redoc", "/openapi.json"))


def test_many_requests_at_once():
    tagger = Names("Kamal")
    c = client(tagger)
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: c.post("/detect", json={"text": TEXT}).status_code, range(40)))
    assert codes == [200] * 40


class Counted(Explainer):
    """A model that gives .9 to a visible value and nothing to the words."""

    def __init__(self):
        super().__init__(SimpleNamespace(tokenizer=SimpleNamespace(mask_token="<mask>")))

    def scores(self, items, kind):
        return [0.0 if "<mask>" in t[a:b] else .9 for t, a, b in items]


def test_explanation_has_offsets_for_javascript():
    if not importlib.util.find_spec("shap"):
        return
    for form in ("NFC", "NFD"):
        text = unicodedata.normalize(form, "😀 café මගේ නම කෝමල 👍🏽 ok")
        name = unicodedata.normalize(form, "කෝමල")
        detector = Detector(Names("කෝමල"))
        start = b.check(detector, text)["items"][0]["spans"][0][0]
        r = b.explain(detector, Counted(), text, start)
        assert cut(text, (r["value"]["start"], r["value"]["end"])) == name and abs(r["value"]["share"] - .9) < 1e-6
        assert [cut(text, (w["start"], w["end"])) for w in r["words"]] == [unicodedata.normalize(form, w) for w in ("café", "මගේ", "නම", "ok")]
        assert b.explain(detector, Counted(), text, start + 1) is None


def test_only_answers_of_the_model_are_explained():
    items = {i["type"]: i["explainable"] for i in ask(TEXT, Names("Kamal"))["items"]}
    assert items == {"PERSON": True, "NIC": False, "PHONE": False}
    assert b.explain(Detector(Names("Kamal")), Counted(), TEXT, TEXT.index("0774")) is None
    r = client().post("/explain", json={"text": TEXT, "start": TEXT.index("0774")})
    assert r.status_code == 404 and "rule" in r.json()["message"]
    assert client().post("/explain", json={"text": "secret77", "start": "x"}).status_code == 422
    assert client().post("/explain", json={"text": "x" * (b.MAX_CHARS + 1), "start": 0}).status_code == 413
    assert client().post("/explain", json={"text": TEXT, "start": 0}, headers={"origin": "https://example.com"}).status_code == 403


def test_missing_model_stops_with_a_clear_message():
    try:
        b.load(ROOT / "no" / "model")
    except SystemExit as e:
        assert "--regex-only" in str(e)
    else:
        raise AssertionError("started without a model")
    assert b.load(ROOT / "no" / "model", regex_only=True)[1] is None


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
