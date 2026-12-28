"""Tests for the parts of the Chrome extension that need no browser. Run: python tests/test_extension.py
The whole extension is tested in a real browser with scripts/test_extension.mjs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import app as b  # noqa: E402
from src.detect.merge import Detector  # noqa: E402
from src.detect.warn import LEVELS  # noqa: E402

EXT = ROOT / "chrome-extension"


def core(code, data):
    """Runs `code` with core.js loaded and `d` = data."""
    script = f"await import({json.dumps((EXT / 'core.js').as_uri())}); const d = {json.dumps(data)}; console.log(JSON.stringify({code}))"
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


def test_extension_and_service_fit_together():
    m = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))
    service = f"http://{b.HOST}:{b.PORT}"
    assert m["host_permissions"] == [service + "/*"] and f'"{service}"' in (EXT / "background.js").read_text(encoding="utf-8")
    assert "permissions" not in m, "the extension needs no other permission"
    files = [*m["content_scripts"][0]["js"], m["background"]["service_worker"], m["action"]["default_popup"], *m["icons"].values()]
    assert all((EXT / f).exists() for f in files)
    dialog = (EXT / "dialog.js").read_text(encoding="utf-8")
    assert all(f"{level}:" in dialog for level in LEVELS)
    assert not any("innerHTML" in p.read_text(encoding="utf-8") for p in EXT.glob("*.js"))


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
