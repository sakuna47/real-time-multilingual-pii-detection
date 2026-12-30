"""Native-speaker check of the Sinhala and Tamil texts of the warning window.

    python -m src.validate.warning_texts page si data/review/warning_texts/sinhala.html     # a page for the speaker
    python -m src.validate.warning_texts apply data/review/warning_texts/answers_si.json    # writes the corrections

The texts are in two files: resources/warnings/<language>.json (sentences of src/detect/warn.py, the key is the English sentence) and
chrome-extension/texts.js (texts of the window itself). `review` in the first file covers both: "needs_review" until a native speaker
has read every text, then "native_speaker". The page works offline and holds no personal data.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from ..common.paths import REPO_ROOT

NAMES = {"si": ("Sinhala", "සිංහල"), "ta": ("Tamil", "தமிழ்")}
WINDOW = REPO_ROOT / "chrome-extension" / "texts.js"
_START = "globalThis.PII_TEXTS = "
# what stands in {1} and {2} on the page, so the speaker reads a whole sentence
EXAMPLES = {"Your message": ["a phone number"], "A name with": ["an address"], "{1} and": ["an address", "a phone number"], "This looks": ["a NIC number"],
            "This could": ["a person's name"], "This one": ["1990-09-04"], "It says": ["1990-09-04"], "birth date": ["1990-09-04"],
            "The language model": ["a password"], "It has the form of an {1}": ["IPv4"], "It starts with {1}, a": ["077"],
            "It starts with {1}, the": ["081", "Kandy"], "It starts like": ["Visa"], "It has the form of a number": ["WP"], "A word": ["phone"],
            "But the words": ["an account number"], "Model": ["xlmr_b3"], "Mask all": ["3"]}


def blanks(text: str) -> list[str]:
    return sorted(re.findall(r"\{\d\}", text))


def window() -> dict[str, dict[str, str]]:
    return json.loads(WINDOW.read_text(encoding="utf-8").removeprefix(_START).rstrip().removesuffix(";"))


def _sentences(language: str) -> Path:
    return REPO_ROOT / "resources" / "warnings" / f"{language}.json"


def load(language: str) -> list[dict]:
    """[{id, en, text}]: the texts of the window first, because everyone sees them."""
    all_texts = window()
    return [{"id": f"window:{k}", "en": en, "text": all_texts[language][k]} for k, en in all_texts["en"].items()] + \
           [{"id": f"warning:{en}", "en": en, "text": t} for en, t in json.loads(_sentences(language).read_text(encoding="utf-8"))["texts"].items()]


def problems(answer: dict, now: dict[str, dict]) -> list[str]:
    out = []
    for c in answer["changes"]:
        row = now.get(c["id"])
        if row is None:
            out.append(f"unknown text: {c['id']}")
        elif c["was"] != row["text"] and unicodedata.normalize("NFC", c["now"]).strip() != row["text"]:
            out.append(f"changed since the page was made: {row['en']}")
        elif not c["now"].strip() or "\n" in c["now"].strip():
            out.append(f"empty or more than one line: {row['en']}")
        elif blanks(c["now"]) != blanks(row["en"]):
            out.append(f"{blanks(row['en'])} must stay in the text: {row['en']}")
    return out


def complete(answer: dict) -> bool:
    """The speaker read every text there is now. A page made before a text was added does not count as complete."""
    return bool(answer.get("read_all")) and answer.get("texts") == len(load(answer["language"]))


def apply(answer: dict) -> int:
    """Writes the corrections, all or none. -> how many texts changed"""
    language = answer["language"]
    if language not in NAMES:
        raise ValueError(f"unknown language {language!r}")
    now = {r["id"]: r for r in load(language)}
    if bad := problems(answer, now):
        raise ValueError("nothing was written:\n  " + "\n  ".join(bad))
    new = {c["id"]: unicodedata.normalize("NFC", c["now"]).strip() for c in answer["changes"]}
    sentences, all_texts = json.loads(_sentences(language).read_text(encoding="utf-8")), window()
    for i, text in new.items():
        where, key = i.split(":", 1)
        (all_texts[language] if where == "window" else sentences["texts"])[key] = text
    if complete(answer):
        sentences["review"] = "native_speaker"
    _sentences(language).write_text(json.dumps(sentences, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    WINDOW.write_text(_START + json.dumps(all_texts, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8", newline="\n")
    return sum(text != now[i]["text"] for i, text in new.items())


def page(language: str) -> str:
    rows = load(language)
    words = {r["en"]: r["text"] for r in rows if r["id"].startswith("warning:")}
    for r in rows:
        if blanks(r["en"]):
            fill = next(v for k, v in EXAMPLES.items() if r["en"].startswith(k))
            r["fill"] = [words.get(v, v) for v in fill]
    data = json.dumps({"language": language, "rows": rows}, ensure_ascii=False).replace("<", "\\u003c")
    name, own = NAMES[language]
    return _PAGE.replace("%NAME%", name).replace("%OWN%", own).replace("%LANG%", language).replace("%COUNT%", str(len(rows))).replace("%DATA%", data)


_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%NAME% texts - please check</title>
<style>
  body { max-width: 760px; margin: 0 auto; padding: 18px 16px 130px; font: 16px/1.5 system-ui, "Segoe UI", "Nirmala UI", "Noto Sans Sinhala", "Noto Sans Tamil", sans-serif; color: #1c1c1e; background: #fff }
  h1 { font-size: 22px; margin: 0 0 8px } h2 { font-size: 17px; margin: 28px 0 4px }
  .box { padding: 12px 14px; border-radius: 10px; background: #f3f5f9 } .box p { margin: 4px 0 }
  .row { padding: 10px 0; border-top: 1px solid #e2e2e7 }
  .en { color: #5b5b62; font-size: 14px }
  textarea { display: block; width: 100%; box-sizing: border-box; margin-top: 3px; padding: 7px 9px; border: 1px solid #cfcfd6; border-radius: 8px; font: inherit; font-size: 17px; resize: none; overflow: hidden }
  .changed textarea { border: 2px solid #1f5fa8; background: #f2f7ff } .wrong textarea { border: 2px solid #b3261e }
  .full { margin-top: 4px; font-size: 14px; color: #1f5fa8 } .bad { color: #b3261e; font-size: 14px }
  #bar { position: fixed; left: 0; right: 0; bottom: 0; padding: 10px 16px; background: #fff; border-top: 1px solid #cfcfd6 }
  #bar > div { max-width: 760px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center }
  button { padding: 9px 14px; border: 1px solid #1f5fa8; border-radius: 9px; background: #1f5fa8; color: #fff; font: inherit; cursor: pointer } button.second { background: #fff; color: #1f5fa8 }
  button:disabled { opacity: .45; cursor: default }
</style>
<h1>Please check the %NAME% texts (%OWN%)</h1>
<div class="box">
  <p>A program warns people before they send personal data to a chatbot. These are its %COUNT% short %NAME% texts. They were written by a computer.</p>
  <p><b>1.</b> Read each text. If it is right and sounds natural, do nothing.</p>
  <p><b>2.</b> If it is wrong or sounds strange, change it in its box.</p>
  <p><b>3.</b> <b>{1}</b> and <b>{2}</b> are blanks that the program fills. Keep them. You may move them. The blue line shows an example.</p>
  <p><b>4.</b> At the end, tick "I read all texts" and press Save. Send the file back.</p>
</div>
<div id="list"></div>
<div id="bar"><div><label><input type="checkbox" id="all"> I read all texts</label><button id="save" disabled>Save my answers</button><button id="copy" class="second" disabled>Copy instead</button><span id="state" role="status"></span></div></div>
<script>
const DATA = %DATA%, KEY = "warning_texts_" + DATA.language, list = document.getElementById("list"), at = (id) => document.getElementById(id);
let saved = {}; try { saved = JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch {}
const make = (name, props) => Object.assign(document.createElement(name), props);
const blanks = (s) => (s.match(/\\{\\d\\}/g) ?? []).sort().join();
const boxes = DATA.rows.map((r, i) => {
  if (i === 0) list.append(make("h2", { textContent: "Buttons and messages of the window" }));
  if (r.id.startsWith("warning:") && !DATA.rows[i - 1].id.startsWith("warning:")) list.append(make("h2", { textContent: "Sentences and words of the warning" }));
  const row = make("div", { className: "row" }), box = make("textarea", { rows: 1, lang: DATA.language, value: saved[r.id]?.was === r.text ? saved[r.id].now : r.text });
  const full = make("div", { className: "full" }), bad = make("div", { className: "bad" });
  box.setAttribute("aria-label", r.en);
  row.append(make("div", { className: "en", textContent: r.en }), box, full, bad);
  list.append(row);
  box.show = () => {
    const now = box.value.trim();
    box.style.height = "auto"; box.style.height = box.scrollHeight + 2 + "px";
    full.textContent = r.fill ? "Example: " + now.replace(/\\{(\\d)\\}/g, (_, n) => r.fill[n - 1] ?? "") : "";
    box.wrong = !now ? "This text is empty." : blanks(now) !== blanks(r.en) ? "Please keep " + blanks(r.en).replaceAll(",", " and ") + " in the text." : "";
    bad.textContent = box.wrong;
    row.className = "row" + (box.wrong ? " wrong" : now !== r.text ? " changed" : "");
  };
  box.addEventListener("keydown", (e) => e.key === "Enter" && e.preventDefault());
  box.addEventListener("input", () => { box.show(); bar(); });
  return box;
});
const changes = () => DATA.rows.map((r, i) => ({ id: r.id, was: r.text, now: boxes[i].value.trim().replace(/\\s*\\n\\s*/g, " ") })).filter((c) => c.now !== c.was);
const answer = () => JSON.stringify({ language: DATA.language, read_all: at("all").checked, texts: DATA.rows.length, saved_at: new Date().toISOString(), changes: changes() }, null, 1);
function bar() {
  const c = changes(), wrong = boxes.filter((b) => b.wrong).length;
  try { localStorage.setItem(KEY, JSON.stringify(Object.fromEntries(c.map((x) => [x.id, x])))); } catch {}
  at("save").disabled = at("copy").disabled = !at("all").checked || wrong > 0;
  at("state").textContent = wrong ? wrong + " need a fix (red)" : c.length + " changed";
}
at("all").addEventListener("change", bar);
at("save").addEventListener("click", () => {
  const a = make("a", { href: URL.createObjectURL(new Blob([answer()], { type: "application/json" })), download: "answers_" + DATA.language + ".json" });
  a.click(); at("state").textContent = "Saved in Downloads. Please send the file back.";
});
at("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(answer()); at("state").textContent = "Copied. Paste it in a message."; } catch { at("state").textContent = "Copying did not work. Please use Save."; }
});
boxes.forEach((b) => b.show()); bar();
addEventListener("resize", () => boxes.forEach((b) => b.show()));
</script>
</html>
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m src.validate.warning_texts")
    sub = p.add_subparsers(dest="do", required=True)
    make = sub.add_parser("page")
    make.add_argument("language", choices=NAMES)
    make.add_argument("out", type=Path)
    sub.add_parser("apply").add_argument("answers", type=Path)
    a = p.parse_args(argv)
    if a.do == "page":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(page(a.language), encoding="utf-8", newline="\n")
        print(f"{len(load(a.language))} texts -> {a.out}")
    else:
        answer = json.loads(a.answers.read_text(encoding="utf-8-sig"))
        try:
            print(f"{apply(answer)} texts changed, review: {'native_speaker' if complete(answer) else 'not finished: texts are missing in this answer'}")
        except ValueError as e:
            raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
