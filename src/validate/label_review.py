"""Pages on which a person checks and corrects the labels of a random part of the test split.

    python -m src.validate.label_review       # -> data/review/test/review_{sinhala,tamil}.html and sample.json

The sample is random inside each language style: 40 prompts with personal data and 10 without, chosen by a hash of the id,
so it is the same on every run and does not depend on what any model finds. The pages never show a model's answer.
The Tamil page leaves out AI4Privacy prompts: that page may go to another person, and the licence forbids passing them on.

The reviewer selects text and picks a type, or clicks a label to change or remove it, then ends every prompt with one of
three buttons (labels are right / text is broken / not sure). Nothing is chosen beforehand. Work stays in the browser;
"Export" downloads labels_<page>_<code>.json for src/validate/label_apply.py.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..common.paths import data_root
from ..pii_data.record import iter_jsonl
from .review_export import CSS

PAGES = {"sinhala": ("si", "si-en", "si-rom"), "tamil": ("ta", "ta-en", "ta-rom")}
WITH_PII, WITHOUT_PII = 40, 10
TYPES = {"PERSON": "Person name", "PHONE": "Phone", "EMAIL": "Email", "ADDRESS": "Address", "LOCATION": "Location", "NIC": "NIC",
         "ID_NUMBER": "Passport / licence / other ID", "BANK_ACCOUNT": "Bank account", "CREDIT_CARD": "Card number or CVV",
         "VEHICLE_NUMBER": "Vehicle number", "DOB": "Date of birth", "USERNAME": "Username", "PASSWORD": "Password",
         "IP_ADDRESS": "IP address"}


def type_of(span: dict) -> str:
    """The type a reviewer sees: NIC is stored as ID_NUMBER with a NIC_ subtype."""
    return "NIC" if span["label"] == "ID_NUMBER" and (span.get("subtype") or "").startswith("NIC_") else span["label"]


def fingerprint(rec: dict) -> str:
    """Changes when the text or a label changes, so answers are never applied to another version of a prompt."""
    spans = [(s["start"], s["end"], type_of(s)) for s in rec["spans"]]
    return hashlib.sha256(json.dumps([rec["text"], spans], ensure_ascii=False).encode()).hexdigest()[:12]


def _order(rec: dict) -> str:
    return hashlib.sha256(f"label-review:{rec['id']}".encode()).hexdigest()


def sample(records: list[dict], varieties: tuple[str, ...], ai4privacy: bool = True) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        if ai4privacy or "ai4privacy" not in (r["origin"].get("dataset") or ""):
            groups[r["ext"]["variety"], bool(r["spans"])].append(r)
    out = [r for v in varieties for pii, n in ((True, WITH_PII), (False, WITHOUT_PII)) for r in sorted(groups[v, pii], key=_order)[:n]]
    return sorted(out, key=_order)


STYLE = CSS + """
.card{scroll-margin-top:84px}.text{white-space:pre-wrap;cursor:text;line-height:2}
.text mark{cursor:pointer;padding:2px 3px}.text mark::after{content:attr(data-name);font:11px ui-monospace,Consolas,monospace;
color:var(--muted);margin-left:4px;user-select:none}
.text mark.now{outline:3px solid var(--accent)}
.bar{border:1px solid var(--accent);border-radius:8px;padding:10px;margin:8px 0;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.bar[hidden]{display:none}.bar b{flex-basis:100%;font-weight:600;overflow-wrap:anywhere}.bar .off{border-color:var(--bad);color:var(--bad)}
.end button[aria-pressed=true]{background:var(--accent);color:#fff;border-color:var(--accent)}
.end button{padding:8px 14px}.card.done{border-left:4px solid var(--ok)}.changed{color:var(--fix);font-size:13px}
.help{font-size:14px}.help ul{margin:6px 0;padding-left:20px}details.help{color:var(--fg)}
button:focus-visible,input:focus-visible,mark:focus-visible{outline:3px solid var(--accent);outline-offset:1px}
"""

SCRIPT = r"""
const KEY = "pii-labels:" + SHEET.id + (SHEET.blind ? ":" + SHEET.code : ""); let S = {};
try { S = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const byId = Object.fromEntries(SHEET.records.map(r => [r.id, r]));
const state = id => S[id] = S[id] || {labels: byId[id].labels.map(x => [...x]), end: "", note: ""};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const cards = [...document.querySelectorAll(".card")];
function save(){ let ok = true; try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { ok = false; }
  document.getElementById("count").textContent = Object.values(S).filter(x => x.end).length + " / " + SHEET.records.length + " checked"
    + (ok ? "" : " (this browser cannot save: export before closing)"); }
function setup(card){
  const id = card.dataset.id, rec = byId[id], chars = Array.from(rec.text), box = card.querySelector(".text"), bar = card.querySelector(".bar");
  let pick = null;
  const hits = (s, e) => state(id).labels.filter(l => l[0] < e && s < l[1]);
  function draw(){
    const st = state(id); box.textContent = ""; let pos = 0;
    const parts = [...st.labels.map(l => [l[0], l[1], SHEET.types[l[2]], "pii"]),
      ...rec.looks.filter(l => !hits(l[0], l[1]).length).map(l => [l[0], l[1], "not personal data", "neg"])].sort((a, b) => a[0] - b[0]);
    for (const [s, e, name, cls] of parts) {
      box.append(chars.slice(pos, s).join("")); const m = document.createElement("mark");
      m.className = cls + (pick && pick[0] === s && pick[1] === e ? " now" : ""); m.dataset.name = name; m.tabIndex = 0;
      m.textContent = chars.slice(s, e).join(""); const open = () => { pick = [s, e]; draw(); };
      m.addEventListener("click", () => { if (getSelection().isCollapsed) open(); });
      m.addEventListener("keydown", ev => { if (ev.key === "Enter") open(); }); box.append(m); pos = e; }
    box.append(chars.slice(pos).join(""));
    bar.hidden = !pick;
    if (pick) { bar.querySelector("b").textContent = "“" + chars.slice(pick[0], pick[1]).join("") + "” is:";
      bar.querySelector(".off").hidden = !hits(...pick).length; }
    card.classList.toggle("done", !!st.end);
    card.querySelector(".changed").textContent = SHEET.blind ? st.labels.length + " marked" : same(st.labels, rec.labels) ? "" : "You changed the labels.";
    card.querySelectorAll(".end button").forEach(b => b.setAttribute("aria-pressed", String(st.end === b.dataset.end)));
  }
  function set(type){ const st = state(id), [s, e] = pick;
    st.labels = st.labels.filter(l => !(l[0] < e && s < l[1])); if (type) st.labels.push([s, e, type]);
    st.labels.sort((a, b) => a[0] - b[0]); st.end = ""; pick = null; getSelection().removeAllRanges(); draw(); save(); }
  box.addEventListener("mouseup", () => setTimeout(() => {
    const sel = getSelection(); if (sel.isCollapsed || !sel.rangeCount) return;
    const r = sel.getRangeAt(0); if (!box.contains(r.startContainer) || !box.contains(r.endContainer)) return;
    const at = (n, o) => { const x = document.createRange(); x.setStart(box, 0); x.setEnd(n, o); return Array.from(x.toString()).length; };
    let s = at(r.startContainer, r.startOffset), e = at(r.endContainer, r.endOffset);
    while (s < e && /\s/.test(chars[s])) s++; while (e > s && /\s/.test(chars[e - 1])) e--;
    if (s < e) { pick = [s, e]; draw(); } }, 0));
  bar.querySelectorAll("button[data-type]").forEach(b => b.addEventListener("click", () => set(b.dataset.type)));
  bar.querySelector(".off").addEventListener("click", () => set(""));
  bar.querySelector(".cancel").addEventListener("click", () => { pick = null; draw(); });
  card.querySelector(".reset").addEventListener("click", () => { delete S[id]; pick = null; card.querySelector(".note").value = ""; draw(); save(); });
  const note = card.querySelector(".note"); note.value = state(id).note;
  note.addEventListener("input", () => { state(id).note = note.value; save(); });
  card.querySelectorAll(".end button").forEach(b => b.addEventListener("click", () => {
    const st = state(id); st.end = st.end === b.dataset.end ? "" : b.dataset.end; pick = null; draw(); save();
    if (st.end) { const next = cards.slice(cards.indexOf(card) + 1).find(c => !state(c.dataset.id).end) || cards.find(c => !state(c.dataset.id).end);
      if (next) next.scrollIntoView({block: "start"}); } }));
  draw();
}
cards.forEach(setup);
function answers(){ const records = {};
  for (const r of SHEET.records) { const st = S[r.id]; if (st && st.end) records[r.id] = {end: st.end, labels: st.labels, note: st.note, fingerprint: r.fingerprint}; }
  const agreed = [...document.querySelectorAll(".agree input")].map(x => x.checked);
  return {sheet: SHEET.id, annotator: document.getElementById("annotator").value.trim() || SHEET.code, ...(SHEET.blind ? {agreed} : {}), records}; }
document.getElementById("export").addEventListener("click", () => { const x = answers(), a = document.createElement("a");
  if (SHEET.blind && !x.agreed.every(Boolean)) { alert("Please read and tick the four boxes at the top first.");
    document.querySelector(".agree").scrollIntoView({block: "center"}); return; }
  a.href = URL.createObjectURL(new Blob([JSON.stringify(x, null, 1)], {type: "application/json"}));
  a.download = "labels_" + SHEET.id + "_" + x.annotator + ".json"; a.click(); });
save();
"""

CHECK_HELP = """
<div class="help"><p><b>For every prompt:</b> read it, correct the green labels if needed, then press one of the three buttons.</p><ul>
<li><b>Something is not labelled:</b> select it with the mouse, then choose its type.</li>
<li><b>A label is too long, too short or has the wrong type:</b> select the right text and choose the type. The old label is replaced.</li>
<li><b>A label is not personal data:</b> click it, then "Not personal data".</li>
<li>Orange dashed numbers are harmless on purpose, such as an order number. If the sentence says it is personal data, select it and give it a type.</li></ul></div>"""

RULES = """
<details class="help"{open}><summary>What counts as personal data?</summary><ul>
<li><b>Names:</b> every name of a person, also famous or invented people. Not gods, figures from myths, companies, streets or products. Leave out titles such as Mr or මහතා / திரு.</li>
<li><b>Endings stay outside:</b> in "Kamalta" or "කමල්ට" only the name is labelled, if it can be split.</li>
<li><b>Address:</b> building, street and postcode together. <b>Location:</b> a town or city that belongs to a person, not every place name.
A postcode alone is also an address. An estate or village where a person lives or works is a location; a town inside a team name is not.</li>
<li><b>IP address:</b> not private ones such as 192.168.1.5, 10.0.0.1 or 127.0.0.1. They are the same in many homes and identify nobody.</li>
<li><b>Date of birth</b> only, not other dates.</li>
<li><b>Bank account:</b> only the number, not the bank's name.</li>
<li><b>Other ID:</b> passport, driving licence, tax number, insurance policy number, also of an organisation. <b>Not</b> order, invoice, shipment,
receipt or reference numbers.</li>
<li><b>Phone:</b> also fax numbers. <b>Card:</b> the card number or the CVV. <b>Vehicle:</b> number plate or chassis number.</li>
<li><b>Text is broken:</b> the translation makes no sense, or the wrong language is used. Small mistakes are fine.</li></ul></details>"""


def render(page: str, records: list[dict], code: str, blind: str = "") -> str:
    """The page. `blind` = the instructions of a page without any labels or hints (src/validate/agreement.py)."""
    done = "I marked everything" if blind else "Labels are right now"
    title = f"Personal data check: {page.split('_')[-1]}" if blind else f"Test set check: {page}"
    buttons = "".join(f'<button data-type="{k}">{html.escape(v)}</button>' for k, v in TYPES.items())
    cards = "".join(f"""
<section class="card" data-id="{html.escape(r['id'])}"><div class="meta"><span>{i} of {len(records)}</span></div>
<div class="text"></div><div class="bar" hidden><b></b>{buttons}<button class="off">Not personal data</button><button class="cancel">Cancel</button></div>
<div class="ctl end"><button data-end="ok">{done}</button><button data-end="broken">Text is broken</button>
<button data-end="unsure">Not sure</button><span class="changed" aria-live="polite"></span></div>
<div class="ctl"><input type="text" class="note" aria-label="Note" placeholder="Note (optional)" style="flex:1"><button class="reset">Start this prompt again</button></div>
</section>""" for i, r in enumerate(records, 1))
    sheet = {"id": page, "code": code, "types": TYPES, "blind": bool(blind), "records": [
        {"id": r["id"], "text": r["text"], "fingerprint": fingerprint(r),
         "labels": [] if blind else [[s["start"], s["end"], type_of(s)] for s in r["spans"]],
         "looks": [] if blind else [[d["start"], d["end"]] for d in r.get("distractors") or []]} for r in records]}
    intro = (blind or CHECK_HELP) + RULES.replace("{open}", " open" if blind else "")
    data = json.dumps(sheet, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head><body>
<header><h1>{title}</h1><span class="count" id="count" aria-live="polite"></span>
<label class="count">Your code <input type="text" id="annotator" value="{code}" size="4"{" readonly" if blind else ""}></label>
<button class="primary" id="export">Export</button></header>
<main>{intro}{cards}</main><script>const SHEET = {data};{SCRIPT}</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    records = list(iter_jsonl(data_root() / "splits" / "sri_lankan" / "test.jsonl"))
    out = data_root() / "review" / "test"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for page, code in (("sinhala", "a1"), ("tamil", "a2")):
        chosen = sample(records, PAGES[page], ai4privacy=page == "sinhala")
        Path(out / f"review_{page}.html").write_text(render(page, chosen, code), encoding="utf-8")
        manifest[page] = {r["id"]: fingerprint(r) for r in chosen}
        types = Counter(t for r in chosen for t in {type_of(s) for s in r["spans"]})
        print(f"{page}: {len(chosen)} prompts, {sum(len(r['spans']) for r in chosen)} labels ->", out / f"review_{page}.html")
        print("  prompts per type:", dict(types.most_common()))
    (out / "sample.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
