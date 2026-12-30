"""Tests for the parts of the Chrome extension that need no browser. Run: python tests/test_extension.py
The whole extension is tested in a real browser with scripts/test_extension.mjs."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import app as b  # noqa: E402
from src.detect.merge import Detector  # noqa: E402
from src.detect.warn import LEVELS  # noqa: E402
from src.validate.warning_texts import window  # noqa: E402

EXT = ROOT / "chrome-extension"


def core(code, data):
    """Runs `code` with texts.js and core.js loaded and `d` = data."""
    script = f"await import({json.dumps((EXT / 'texts.js').as_uri())}); await import({json.dumps((EXT / 'core.js').as_uri())}); const d = {json.dumps(data)}; console.log(JSON.stringify({code}))"
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr[-400:]
    return json.loads(r.stdout)


def test_the_browser_masks_exactly_as_the_service():
    texts = ["😀 call 0774829163, phone 077 482 9163, NIC eka 902483459V", "මගේ දුරකථන අංකය 0774829163 a@b.lk", "cafe\u0301 call 0774829163"]
    answers = [b.check(Detector(), t) for t in texts]
    out = core("d.map(([t, items]) => PII.apply(t, PII.edits(items, new Set(items.keys()))))", [[t, a["items"]] for t, a in zip(texts, answers)])
    assert out == [a["masked"] for a in answers] and all("PHONE_1" in o for o in out)


def test_what_is_ticked_at_first():
    code = "[...PII.preselect(d.map((level) => ({ level })))]"
    assert core(code, ["notice", "notice"]) == [] and core(code, ["careful", "notice"]) == [0, 1]


def test_a_mask_is_not_personal_data():
    texts = {"my password is [PASSWORD_1]": ["[PASSWORD_1]"], "my password is [PASSWORD_1].": ["[PASSWORD_1]."], "password PASSWORD_1 [NAME_2]": ["PASSWORD_1"],
             "I am [NAME_1] Perera": ["[NAME_1] Perera"], "password is [abc_1]": ["[abc_1]"], "call 0774829163": ["0774829163"]}
    data = [[t, [{"spans": [[t.index(v), t.index(v) + len(v)] for v in values]}]] for t, values in texts.items()]
    assert core("d.map(([t, items]) => PII.unmasked(items, t).length)", data) == [0, 0, 1, 1, 1, 1]


def test_marks_follow_the_typing():
    text = "call 0774829163 or a@b.lk"
    items = [{"id": 1, "spans": [[5, 15]]}, {"id": 2, "spans": [[19, 25]]}]
    changed = {"please " + text: ["0774829163", "a@b.lk"], text + " now": ["0774829163", "a@b.lk"], "call 0774829163 and a@b.lk": ["0774829163", "a@b.lk"],
               "call 077482916 or a@b.lk": ["a@b.lk"], "call 07748X29163 or a@b.lk": ["a@b.lk"], "call  or a@b.lk": ["a@b.lk"], text: ["0774829163", "a@b.lk"], "": []}
    out = core("d.after.map((t) => PII.follow(d.items, d.text, t).flatMap((i) => i.spans.map(([a, b]) => t.slice(a, b))))", {"items": items, "text": text, "after": list(changed)})
    assert out == list(changed.values())


def test_extension_and_service_fit_together():
    m = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))
    service = f"http://{b.HOST}:{b.PORT}"
    assert m["host_permissions"] == [service + "/*"] and f'"{service}"' in (EXT / "background.js").read_text(encoding="utf-8")
    assert m["permissions"] == ["storage"], "storage keeps the chosen language; the extension needs no other permission"
    files = [*m["content_scripts"][0]["js"], m["background"]["service_worker"], m["action"]["default_popup"], *m["icons"].values()]
    assert all((EXT / f).exists() for f in files)
    assert all(f"level_{level}" in window()["en"] for level in LEVELS)
    assert not any("innerHTML" in p.read_text(encoding="utf-8") for p in EXT.glob("*.js"))


def test_every_text_of_the_window_exists_and_is_used():
    code = "".join(p.read_text(encoding="utf-8") for p in EXT.glob("*.js") if p.name != "texts.js")
    keys = set(window()["en"])
    asked = set(re.findall(r"""\bt\("(\w+)\"""", code))
    assert asked <= keys, asked - keys
    made = {f"level_{x}" for x in LEVELS} | {f"error_{x}" for x in ("offline", "slow", "failed", "reload", "too_long", "nothing", "explain")}
    assert keys == asked | made, keys ^ (asked | made)


def test_language_of_the_window():
    code = """d.map(([language, ...a]) => { PII.language = language; return PII.t(...a) })"""
    texts = window()
    assert core(code, [["en", "edit"], ["si", "edit"], ["ta", "says", "X {2}"], ["fr", "edit"], ["si", "missing"]]) == \
        [texts["en"]["edit"], texts["si"]["edit"], texts["ta"]["says"].replace("{1}", "X {2}"), texts["en"]["edit"], ""]
    code = "d.map(([e, explaining]) => PII.problem(e, explaining))"
    assert core(code, [[{"error": "offline"}, False], [{"error": "failed"}, True], [{"error": "origin", "message": "m"}, False], [{"error": "x"}, False]]) == \
        [texts["en"][k] if k != "m" else k for k in ("error_offline", "error_explain", "m", "error_failed")]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            if name != "test_extension_and_service_fit_together" and not shutil.which("node"):
                print("SKIP", name, "(needs Node)")
                continue
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    sys.exit(1 if failed else 0)
