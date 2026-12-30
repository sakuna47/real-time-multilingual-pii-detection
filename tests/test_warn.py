"""Tests for the warnings and the masking. Run: python tests/test_warn.py"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detect import warn as w  # noqa: E402
from src.detect.evaluate_merge import ALL_TYPES  # noqa: E402
from src.detect.regex_engine import Detection, detect  # noqa: E402
from src.validate import warning_texts as wt  # noqa: E402

TEXT = "mage nama Kamal, NIC eka 902483459V, call 0774829163 or 077 482 9163"


def hit(text, value, label, score=0.999, layer="L2", subtype=None, nth=0, reasons=()):
    start = [m.start() for m in re.finditer(re.escape(value), text)][nth]
    return Detection(start, start + len(value), label, subtype, value, score, "x", tuple(reasons), layer=layer)


def found():
    return [hit(TEXT, "Kamal", "PERSON", reasons=["the sentence reads like a person's name"]), *detect(TEXT)]


def test_every_type_has_a_text():
    assert set(ALL_TYPES) | {"CVV"} == set(w.TYPES)
    assert all(t[0] in w.LEVELS and all(t) for t in w.TYPES.values()) and set(w.TITLES) == set(w.LEVELS)
    assert len({t[2] for t in w.TYPES.values()}) == len(w.TYPES)


def test_same_number_in_two_spellings_is_one_item():
    items = w.warn(found())["items"]
    phone = [i for i in items if i["type"] == "PHONE"]
    assert len(phone) == 1 and len(phone[0]["spans"]) == 2


def test_nothing_personal_unless_asked():
    out = json.dumps(w.warn(found()), ensure_ascii=False)
    assert not any(x in out for x in ("Kamal", "902483459", "0774829163", "1990"))
    nic = next(i for i in w.warn(found(), personal=True)["items"] if i["type"] == "NIC")
    assert nic["value"] == "902483459V" and "1990" in nic["risk"]


def test_most_serious_first_and_level():
    r = w.warn(found())
    assert r["level"] == "stop" and r["items"][0]["type"] == "NIC"
    t = "Gandhi was born in Porbandar"
    r = w.warn([hit(t, "Gandhi", "PERSON"), hit(t, "Porbandar", "LOCATION")])
    assert r["level"] == "notice" and not r["together"]
    assert w.warn([])["level"] is None


def test_name_with_two_details_is_raised():
    t = "Kamal, 12 Galle Road, kamal@mail.lk"
    name, home, mail = hit(t, "Kamal", "PERSON"), hit(t, "12 Galle Road", "ADDRESS"), hit(t, "kamal@mail.lk", "EMAIL")
    assert w.warn([name, home])["level"] == "careful"
    r = w.warn([name, home, mail])
    assert r["level"] == "stop" and "an address and an email address" in r["together"]
    assert w.warn([home, mail])["level"] == "careful"


def test_wording_follows_the_certainty():
    t = "Kamal"
    assert w.warn([hit(t, "Kamal", "PERSON", .995)])["items"][0]["what"].startswith("This looks like")
    r = w.warn([hit(t, "Kamal", "PERSON", .9)])
    assert "not certain" in r["items"][0]["what"] and "may contain" in r["summary"]
    assert not w.is_sure(hit("0774829163", "0774829163", "PHONE", .75, "L1")) and w.is_sure(hit("0774829163", "0774829163", "PHONE", .75, "L1+L2"))


def test_every_reason_of_the_engine_has_plain_words():
    unknown = {r for d in engine_samples() for r in d.reasons if w.plain(r) is None}
    assert not unknown, unknown


def engine_samples():
    samples = ["my NIC is 902483459V", "NIC 199512345678", "invoice 199512345678", "call 0774829163", "011 2345678", "+94 77 482 9163",
               "phone +44 20 7946 0958", "WP CAB-1234", "CAB-1234 plate", "17 ශ්‍රී 8708 වාහන", "card 4111 1111 1111 1111 cvv 123",
               "order 4111 1111 1111 1111", "server 8.8.8.8", "version 8.8.8.8", "2001:db8:1::1", "VIN JTDBR32E720123456", "a@b.lk",
               "acc 0774829163", "phone 94774829163"]
    return [d for t in samples for d in detect(t, 0)]


def test_every_sentence_exists_in_sinhala_and_tamil():
    from backend.app import REGEX_ONLY
    from src.detect.merge import NAMES
    from src.detect.regex_engine import _BUT, _NEARBY
    used = {*w.TITLES.values(), REGEX_ONLY, *(x for t in w.TYPES.values() for x in (t[1], t[3], t[4])), *(t for _, t in w._PLAIN if t), *NAMES.values(),
            *(v.split("suggest ")[1] for v in _BUT.values() if "suggest" in v), *(v.split(" word")[0] for v in _NEARBY.values()), "account", "password",
            "No personal data found.", "Your message seems to contain {1}.", "Your message may contain {1}.", "A name with {1} can point to one person.",
            "{1} and {2}", "This looks like {1}.", "This could be {1}, but it is not certain.", "This one says: {1}.",
            "birth date {1}, sex female", "birth date {1}, sex male"}
    for language in ("si", "ta"):
        have = w.texts(language)
        assert used == set(have), (language, used ^ set(have))
        assert all(wt.blanks(en) == wt.blanks(t) and t == t.strip() and t for en, t in have.items())


def test_a_warning_in_sinhala_or_tamil_has_no_english_words():
    t = "Kamal"
    model = [hit(t, t, k, s, reasons=[f"the sentence reads like {v}"]) for k, v in __import__("src.detect.merge", fromlist=["NAMES"]).NAMES.items() for s in (.9, .999)]
    fine = re.compile(r"NIC|IPv[46]|IP|CVV|CV|WP|CAB|Visa|Mastercard|American Express|Colombo|\\+94")
    for language, letters in (("si", "[\u0d80-\u0dff]"), ("ta", "[\u0b80-\u0bff]")):
        for d in [*engine_samples(), *model]:
            r = w.warn([d], personal=True, language=language)
            words = [r["title"], r["summary"], *(x for i in r["items"] for x in (i["what"], *i["why"], i["risk"], i["advice"]))]
            for x in words:
                assert re.search(letters, x) and not re.search("[A-Za-z{}]", fine.sub("", x)), (language, x)


def test_only_the_words_change_with_the_language():
    en, si = w.warn(found()), w.warn(found(), language="si")
    same = lambda r: (r["level"], [(i["type"], i["level"], i["sure"], i["spans"]) for i in r["items"]])  # noqa: E731
    assert same(en) == same(si) and en["summary"] != si["summary"]
    assert "Kamal" not in json.dumps(si, ensure_ascii=False)
    nic = next(i for i in w.warn(found(), True, "ta")["items"] if i["type"] == "NIC")
    assert "1990-09-04" in nic["risk"] and "sex" not in nic["risk"]
    try:
        w.warn(found(), language="../en")
    except ValueError:
        return
    raise AssertionError("an unknown language must be refused")


def test_window_texts_are_complete():
    all_texts = wt.window()
    assert set(all_texts) == set(w.LANGUAGES)
    for language in ("si", "ta"):
        assert list(all_texts[language]) == list(all_texts["en"])
        assert all(t and wt.blanks(t) == wt.blanks(all_texts["en"][k]) for k, t in all_texts[language].items())


def test_corrections_of_a_speaker():
    import tempfile
    old = wt.REPO_ROOT, wt.WINDOW
    before = {r["en"]: r for r in wt.load("ta")}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "resources" / "warnings").mkdir(parents=True)
        (root / "resources" / "warnings" / "ta.json").write_bytes((ROOT / "resources" / "warnings" / "ta.json").read_bytes())
        (root / "texts.js").write_bytes(wt.WINDOW.read_bytes())
        wt.REPO_ROOT, wt.WINDOW = root, root / "texts.js"
        try:
            change = lambda en, now, was=None: {"id": before[en]["id"], "was": was or before[en]["text"], "now": now}  # noqa: E731
            for bad in (change("This looks like {1}.", "x"), change("Stop", " "), change("Stop", "x", was="other"), {"id": "window:nothing", "was": "", "now": "x"}):
                files = [(root / "texts.js").read_bytes(), (root / "resources" / "warnings" / "ta.json").read_bytes()]
                try:
                    wt.apply({"language": "ta", "read_all": True, "changes": [change("Go back", "ok"), bad]})
                except ValueError:
                    assert files == [(root / "texts.js").read_bytes(), (root / "resources" / "warnings" / "ta.json").read_bytes()]
                else:
                    raise AssertionError(bad)
            old_page = {"language": "ta", "read_all": True, "texts": len(before) - 1, "changes": []}
            assert wt.apply(old_page) == 0
            assert json.loads((root / "resources" / "warnings" / "ta.json").read_text(encoding="utf-8"))["review"] == "needs_review"
            answer = {"language": "ta", "read_all": True, "texts": len(before), "changes": [change("Stop", "S "), change("This looks like {1}.", "{1} L")]}
            assert wt.apply(answer) == 2 and wt.apply(answer) == 0
            after = {r["en"]: r["text"] for r in wt.load("ta")}
            assert after == {**{k: r["text"] for k, r in before.items()}, "Stop": "S", "This looks like {1}.": "{1} L"}
            assert json.loads((root / "resources" / "warnings" / "ta.json").read_text(encoding="utf-8"))["review"] == "native_speaker"
        finally:
            wt.REPO_ROOT, wt.WINDOW = old


def test_page_for_the_speaker():
    for language in ("si", "ta"):
        html = wt.page(language)
        assert "%" not in re.sub(r"\d+%", "", html) and "http" not in html
        assert all(json.dumps(r["text"], ensure_ascii=False) in html for r in wt.load(language))


def test_mask_and_back():
    masked, values = w.mask(TEXT, found())
    assert masked == "mage nama [NAME_1], NIC eka [NIC_1], call [PHONE_1] or [PHONE_1]"
    assert w.unmask("Dear [NAME_1], your NIC is [NIC_1]. [NAME_9]", values) == "Dear Kamal, your NIC is 902483459V. [NAME_9]"


def test_mask_avoids_tags_the_user_typed_and_keeps_what_the_user_wants():
    t = "[NAME_1] and Kamal and Nimal"
    masked, values = w.mask(t, [hit(t, "Kamal", "PERSON"), hit(t, "Nimal", "PERSON")])
    assert masked == "[NAME_1] and [NAME_2] and [NAME_3]" and w.unmask(masked, values) == t
    masked, _ = w.mask(t, [hit(t, "Kamal", "PERSON"), hit(t, "Nimal", "PERSON")], keep={t.index("Kamal")})
    assert masked == "[NAME_1] and Kamal and [NAME_2]"


def test_passwords_differ_by_case_and_sinhala_names_stay_apart():
    t = "Abc@1 abc@1 කමල් කමල කමල්"
    masked, _ = w.mask(t, [hit(t, "Abc@1", "PASSWORD"), hit(t, "abc@1", "PASSWORD"), hit(t, "කමල්", "PERSON"),
                           hit(t, "කමල ", "PERSON"), hit(t, "කමල්", "PERSON", nth=1)])
    assert masked.startswith("[PASSWORD_1] [PASSWORD_2] [NAME_1] [NAME_2]") and masked.endswith("[NAME_1]")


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
