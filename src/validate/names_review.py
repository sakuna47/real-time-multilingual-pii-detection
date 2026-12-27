"""Page to accept or reject the missing names from src/validate/find_names.py.

    python -m src.validate.names_review validate test     # -> data/review/names/review_<split>.html
    python -m src.validate.names_review --doubtful        # -> data/review/names/review_doubtful.html

--doubtful asks about the word groups in data/review/names/doubtful.json, all splits together. Nothing is chosen
beforehand: on the pages per split every name starts as "yes", and in the first review no name was refused.

One card per prompt. Every suggested name starts as "yes"; click a name that is wrong, add names the LLM missed, then
press "Checked". Work is kept in the browser; "Export CSV" downloads names_<split>_<annotator>.csv with one row per
decision. Only checked prompts are exported. Rows: id, start, end, value, verdict (yes / no / added / checked).
"checked" is written once per prompt, so a prompt where every name was refused is still known to be reviewed.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path

from ..common.paths import data_root
from ..pii_data.record import iter_jsonl
from .find_names import FILES
from .review_export import CSS

VERDICTS = {"yes", "no", "added", "checked"}

STYLE = CSS + """
button.name{font:inherit;padding:0 4px;border-radius:4px;border:2px solid var(--piib);background:var(--pii);color:inherit}
button.name[aria-pressed=false]{border:2px dashed var(--bad);background:none;text-decoration:line-through}
button:focus-visible,input:focus-visible{outline:3px solid var(--accent);outline-offset:1px}
mark.pii{background:none;border-bottom:1px dotted var(--muted)}
.card.done{border-left:4px solid var(--ok)}.card input[type=text]{flex:1;min-width:220px}
.help{font-size:14px;margin:0}
"""

SCRIPT = r"""
const KEY = "pii-names:" + SHEET.id; let S = {};
try { S = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const get = id => S[id] = S[id] || {no: [], add: "", done: false};
function save(){ try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {}
  document.getElementById("count").textContent = Object.values(S).filter(x => x.done).length + " / " + SHEET.n + " prompts checked"; }
document.querySelectorAll(".card").forEach(c => {
  const id = c.dataset.id, st = get(id), done = c.querySelector(".done-btn"), add = c.querySelector("input");
  const paint = () => { c.classList.toggle("done", st.done); done.textContent = st.done ? "Checked ✓ (undo)" : "Checked"; };
  c.querySelectorAll("button.name").forEach(b => {
    b.setAttribute("aria-pressed", String(!st.no.includes(b.dataset.at)));
    b.addEventListener("click", () => { const at = b.dataset.at;
      st.no = st.no.includes(at) ? st.no.filter(x => x !== at) : [...st.no, at];
      b.setAttribute("aria-pressed", String(!st.no.includes(at))); save(); }); });
  add.value = st.add; add.addEventListener("input", () => { st.add = add.value; save(); });
  done.addEventListener("click", () => { st.done = !st.done; paint(); save();
    if (st.done) { const next = [...document.querySelectorAll(".card")].find(x => !get(x.dataset.id).done);
      if (next) { next.scrollIntoView({block: "center"}); next.querySelector(".done-btn").focus({preventScroll: true}); } } });
  paint();
});
const cell = s => { s = String(s); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
function rows(){ const out = [["id", "start", "end", "value", "verdict", "annotator"]], who = document.getElementById("annotator").value || "a1";
  document.querySelectorAll(".card").forEach(c => { const id = c.dataset.id, st = get(id); if (!st.done) return;
    out.push([id, "", "", "", "checked", who]);
    c.querySelectorAll("button.name").forEach(b => { const [s, e] = b.dataset.at.split("-");
      out.push([id, s, e, b.textContent, st.no.includes(b.dataset.at) ? "no" : "yes", who]); });
    st.add.split(";").map(x => x.trim()).filter(Boolean).forEach(v => out.push([id, "", "", v, "added", who])); });
  return out; }
document.getElementById("export").addEventListener("click", () => {
  const a = document.createElement("a"), who = document.getElementById("annotator").value || "a1";
  a.href = URL.createObjectURL(new Blob(["\ufeff" + rows().map(r => r.map(cell).join(",")).join("\n")], {type: "text/csv"}));
  a.download = "names_" + SHEET.id + "_" + who + ".csv"; a.click(); });
save();
"""


def body(r: dict, cands: list[dict]) -> str:
    marks = [(s["start"], s["end"], s["label"], None) for s in r["spans"]]
    marks += [(c["start"], c["end"], "", f"{c['start']}-{c['end']}") for c in cands]
    out, pos, text = [], 0, r["text"]
    for s, e, label, at in sorted(marks):
        out.append(html.escape(text[pos:s]))
        t = html.escape(text[s:e])
        out.append(f'<button class="name" data-at="{at}" aria-pressed="true">{t}</button>' if at else
                   f'<mark class="pii">{t}<sub>{label}</sub></mark>')
        pos = e
    return ("".join(out) + html.escape(text[pos:])).replace("\n", "<br>")


def render(split: str, records: list[dict], cands: dict[str, list[dict]]) -> str:
    cards = "".join(f"""
<section class="card" data-id="{html.escape(r['id'])}"><div class="meta"><span>{i} of {len(records)}</span>
<span>{html.escape(r['ext']['variety'])}</span><span>{html.escape(r['id'])}</span></div>
<div class="text">{body(r, cands[r['id']])}</div>
<div class="ctl"><input type="text" aria-label="Names that are missing" placeholder="Other missing names, copied from the text, separated by ;">
<button class="primary done-btn">Checked</button></div></section>""" for i, r in enumerate(records, 1))
    sheet = json.dumps({"id": split, "n": len(records)})
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Names to check: {split}</title><style>{STYLE}</style></head><body>
<header><h1>Names to check: {split}</h1><span class="count" id="count" aria-live="polite"></span>
<label class="count">Your code <input type="text" id="annotator" value="a1" size="4"></label>
<button class="primary" id="export">Export CSV</button></header>
<main><p class="help">Green boxes are names we may have forgotten to label. <b>Click a box if it is not a person's name</b>, or if the box
cuts the name in the wrong place (then type the right name below). Famous and fictional people count as names. Companies, places, gods and
products do not. Then press <b>Checked</b>.</p>{cards}</main>
<script>const SHEET = {sheet};{SCRIPT}</script></body></html>"""


DOUBT_SCRIPT = r"""
const KEY = "pii-names:doubtful"; let S = {};
try { S = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const cards = [...document.querySelectorAll(".card")];
function paint(){ cards.forEach(c => { c.classList.toggle("done", !!S[c.dataset.key]);
    c.querySelectorAll("button[data-v]").forEach(b => b.setAttribute("aria-pressed", String(S[c.dataset.key] === b.dataset.v))); });
  document.getElementById("count").textContent = cards.filter(c => S[c.dataset.key]).length + " / " + cards.length + " answered"; }
cards.forEach(c => c.querySelectorAll("button[data-v]").forEach(b => b.addEventListener("click", () => {
  S[c.dataset.key] = b.dataset.v; try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} paint();
  const next = cards.find(x => !S[x.dataset.key]); if (next) next.scrollIntoView({block: "center"}); })));
const cell = s => { s = String(s); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
function rows(){ const who = document.getElementById("annotator").value || "a1", out = [["value", "verdict", "annotator"]];
  cards.forEach(c => { const v = S[c.dataset.key]; if (v) JSON.parse(c.dataset.values).forEach(x => out.push([x, v, who])); }); return out; }
document.getElementById("export").addEventListener("click", () => {
  const a = document.createElement("a"), who = document.getElementById("annotator").value || "a1";
  a.href = URL.createObjectURL(new Blob(["\ufeff" + rows().map(r => r.map(cell).join(",")).join("\n")], {type: "text/csv"}));
  a.download = "names_doubtful_" + who + ".csv"; a.click(); });
paint();
"""
DOUBT_STYLE = STYLE + """
.ans{font-size:15px;padding:8px 18px}.ans[aria-pressed=true]{background:var(--accent);color:#fff;border-color:var(--accent)}
.card h2{font-size:20px;margin:0 0 6px;overflow-wrap:anywhere}.ex{margin:4px 0;color:var(--muted);overflow-wrap:anywhere}
.ex b{color:var(--fg);background:var(--pii);padding:0 3px;border-radius:3px}
"""


def render_doubtful(groups: list[list[str]], examples: dict[str, list[tuple[str, int, int]]], per_group: int = 4) -> str:
    """One question per group of spellings, with sentences from the data. examples: value -> [(text, start, end)]."""
    cards = []
    for i, g in enumerate(groups, 1):
        found = [x for k in range(per_group) for v in g for x in examples[v][k:k + 1]][:per_group]   # every spelling first
        ex = "".join(f'<p class="ex">…{html.escape(t[max(0, s - 60):s])}<b>{html.escape(t[s:e])}</b>{html.escape(t[e:e + 60])}…</p>'
                     for t, s, e in found)
        n = sum(len(examples[v]) for v in g)
        cards.append(f"""
<section class="card" data-key="{html.escape(g[0])}" data-values="{html.escape(json.dumps(g, ensure_ascii=False))}">
<div class="meta"><span>{i} of {len(groups)}</span><span>used {n} times</span></div><h2>{html.escape(', '.join(g))}</h2>{ex}
<div class="ctl"><button class="ans" data-v="yes">Yes, a person's name</button><button class="ans" data-v="no">No</button></div></section>""")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Doubtful names</title><style>{DOUBT_STYLE}</style></head><body>
<header><h1>Doubtful names</h1><span class="count" id="count" aria-live="polite"></span>
<label class="count">Your code <input type="text" id="annotator" value="a1" size="4"></label>
<button class="primary" id="export">Export CSV</button></header>
<main><p class="help">Is the marked word the name of a person <b>in these sentences</b>? Say <b>Yes</b> for real, famous or story people
whose name a real person could have (Harry Potter). Say <b>No</b> for ordinary words, companies, products, places, gods, animals, and
hero or monster names (Captain America).</p>{"".join(cards)}</main><script>{DOUBT_SCRIPT}</script></body></html>"""


def doubtful_page(folder: Path, splits_dir: Path) -> int:
    groups = json.loads((folder / "doubtful.json").read_text(encoding="utf-8"))
    examples: dict[str, list] = {v: [] for g in groups for v in g}
    for s in FILES:
        cands = [c for c in iter_jsonl(folder / f"{s}.jsonl") if c["value"] in examples]
        ids = {c["id"] for c in cands}
        texts = {r["id"]: r["text"] for r in iter_jsonl(splits_dir / FILES[s]) if r["id"] in ids}
        for c in cands:
            examples[c["value"]].append((texts[c["id"]], c["start"], c["end"]))
    (folder / "review_doubtful.html").write_text(render_doubtful(groups, examples), encoding="utf-8")
    return len(groups)


def read_decisions(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r.get("verdict") not in VERDICTS]
    if bad:
        raise ValueError(f"{path}: unknown verdict in {bad[0]}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splits", nargs="*", metavar="split", help="train, validate, test")
    ap.add_argument("--doubtful", action="store_true")
    args = ap.parse_args(argv)
    if set(args.splits) - set(FILES) or not (args.splits or args.doubtful):
        ap.error("give one or more of: train validate test, or --doubtful")
    folder = data_root() / "review" / "names"
    if args.doubtful:
        print(doubtful_page(folder, data_root() / "splits" / "sri_lankan"), "questions ->", folder / "review_doubtful.html")
    for s in args.splits:
        cands: dict[str, list[dict]] = {}
        for c in iter_jsonl(folder / f"{s}.jsonl"):
            cands.setdefault(c["id"], []).append(c)
        records = [r for r in iter_jsonl(data_root() / "splits" / "sri_lankan" / FILES[s]) if r["id"] in cands]
        (folder / f"review_{s}.html").write_text(render(s, records, cands), encoding="utf-8")
        print(f"{s}: {len(records)} prompts, {sum(map(len, cands.values()))} names -> {folder / f'review_{s}.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
