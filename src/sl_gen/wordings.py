"""Extra TRAIN wordings for look-alike numbers (resources/sl/negative_wordings.csv).

    python -m src.sl_gen.wordings                 # check the list
    python -m src.sl_gen.wordings --review        # also write data/review/wordings_review.html
    python -m src.sl_gen.wordings --apply data/review/wordings_sinhala.csv data/review/wordings_tamil.csv
    python -m src.sl_gen.negatives --rewrite-train   # then put the accepted ones into the train negatives

The training hard negatives had one sentence per number kind and variety, so a model could learn the
sentence instead of the context. This list adds up to five per slot. `{X}` is where the number goes.
Validate and test keep their own held-out wordings (negatives.HELDOUT): none of those words may appear
here, or the false-positive rate on test would stop measuring unseen wordings.
Sentences were written by the agent; only rows a native speaker accepted (needs_review = no) may be used.
"""

from __future__ import annotations

import argparse
import csv
import html
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from ..common.paths import REPO_ROOT, data_root
from ..pii_data.record import detect_scripts
from .varieties import VARIETIES
from .varieties import get as get_variety

PATH = REPO_ROOT / "resources" / "sl" / "negative_wordings.csv"
PER_SLOT = 5
# the content words of negatives.HELDOUT, as stems
HELDOUT_WORDS = re.compile(
    r"\bbills?\b|courier|\breference|\bschedul|\bitems?\b|\btransaction|\bstock|\bpayment"
    r"|බිල්|කුරියර්|යොමු|නියමිත|අයිතම|ගනුදෙනු|ගබඩා|ගෙවීම්"
    r"|பில்|கூரியர்|குறிப்ப|திட்டமிட|இலக்கம்|பரிவர்த்தனை|களஞ்சிய|கட்டண", re.I)


def load(path: Path = PATH) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def accepted(rows: list[dict] | None = None) -> dict[tuple[str, str], list[dict]]:
    """(kind, variety) -> rows a native speaker accepted."""
    out: dict[tuple[str, str], list[dict]] = {}
    for r in load() if rows is None else rows:
        if r["needs_review"] == "no":
            out.setdefault((r["kind"], r["variety"]), []).append(r)
    return out


def apply_review(rows: list[dict], answers: list[dict]) -> tuple[list[dict], Counter]:
    """Rows after the reviewer's answers: ok -> accepted, fix -> new text, remove -> dropped.
    Rows without an answer keep needs_review = yes, so they are not used."""
    by_id = {a["id"]: a for a in answers}
    if unknown := set(by_id) - {r["id"] for r in rows}:
        raise ValueError(f"answers for unknown wordings: {sorted(unknown)}")
    out, n = [], Counter()
    for r in rows:
        a = by_id.get(r["id"])
        verdict = a["verdict"] if a else "no_answer"
        n[verdict] += 1
        if verdict == "remove":
            continue
        if verdict == "fix":
            r = {**r, "text": unicodedata.normalize("NFC", a["text"].strip())}
        elif verdict == "ok" and a["text"] != r["text"]:
            raise ValueError(f"{r['id']}: the accepted text is not the text in the list")
        elif verdict not in ("ok", "no_answer"):
            raise ValueError(f"{r['id']}: unknown verdict {verdict!r}")
        out.append({**r, "needs_review": "no"} if a else r)
    return out, n


def save(rows: list[dict], path: Path = PATH) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "kind", "variety", "meaning", "text", "needs_review"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def problems(rows: list[dict]) -> list[str]:
    from .negatives import CLAUSES, CLAUSES_TA_MIX, CLAUSES_V2, HELDOUT
    out, seen = [], Counter(r["text"] for r in rows)
    used = {t for table in (CLAUSES, CLAUSES_V2, CLAUSES_TA_MIX, HELDOUT) for k in table.values() for t in k.values()}
    for r in rows:
        text, v = r["text"], get_variety(r["variety"])
        bare = text.replace("{X}", " ")
        scripts = set(detect_scripts(bare))
        want = {"Latn"} if v.romanized else {v.native_script} | ({"Latn"} if v.code_mixed else set())
        if text.count("{X}") != 1:
            out.append(f"{r['id']}: needs exactly one {{X}}")
        if scripts != want:
            out.append(f"{r['id']}: scripts {sorted(scripts)}, expected {sorted(want)}")
        if m := HELDOUT_WORDS.search(bare):
            out.append(f"{r['id']}: held-out word {m.group()!r}")
        if seen[text] > 1 or text in used:
            out.append(f"{r['id']}: wording already used")
        if re.search(r"\d", bare):
            out.append(f"{r['id']}: digits outside {{X}}")
    slots = Counter((r["kind"], r["variety"]) for r in rows)
    out += [f"{k} {v}: {slots[(k, v)]} wordings, expected 1 to {PER_SLOT}" for k in HELDOUT for v in VARIETIES
            if not 1 <= slots[(k, v)] <= PER_SLOT]
    return out


CSS = """
:root{--bg:#f5f6f8;--card:#fff;--fg:#1b2430;--muted:#5d6878;--line:#d8dde5;--num:#fdeedd;--ok:#11795f;--fix:#a0570f;--bad:#b3261e;--accent:#2457c5}
@media (prefers-color-scheme:dark){:root{--bg:#11161d;--card:#18202a;--fg:#e3e8ef;--muted:#99a4b3;--line:#2c3746;--num:#3b2a17;--ok:#5fd0ac;--fix:#f0b36a;--bad:#ff8a80;--accent:#3d6fd9;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,"Segoe UI","Nirmala UI",sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
h1{font-size:17px;margin:0 8px 0 0}h2{font-size:15px;margin:22px 0 0}main{max-width:860px;margin:0 auto;padding:12px 16px 60px}
.help{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;margin-top:10px;padding:10px 14px}
.mean{color:var(--muted);font-size:14px}.row{border-top:1px solid var(--line);margin-top:10px;padding:10px 0 2px 10px;border-left:4px solid transparent}
.row.ok{border-left-color:var(--ok)}.row.fix{border-left-color:var(--fix)}.row.remove{border-left-color:var(--bad)}
.t{font-size:18px;overflow-wrap:anywhere}.t b{font-weight:500;background:var(--num);border-radius:3px;padding:0 3px}
.v{font-size:12px;color:var(--muted)}.row.remove .t{text-decoration:line-through}
button{font:inherit;font-size:14px;padding:5px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.ctl{display:flex;gap:6px;margin-top:6px}input{width:100%;font:inherit;font-size:16px;margin-top:6px;padding:6px 8px;border:1px solid var(--fix);border-radius:6px;background:var(--bg);color:var(--fg)}
.err{color:var(--bad);font-size:13px}#count{color:var(--muted);margin-left:auto}[hidden]{display:none!important}
"""
JS = r"""
const KEY="pii-wordings-v1"; let m={}, lang="si";
try{m=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const rows=[...document.querySelectorAll(".row")], $=id=>document.getElementById(id);
const good=s=>(s||"").split("{X}").length===2;
function save(){try{localStorage.setItem(KEY,JSON.stringify(m))}catch(e){}paint()}
function paint(){
  let n=0,all=0;
  rows.forEach(r=>{const x=m[r.dataset.id]||{}; r.className="row "+(x.v||"");
    r.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.v===x.v));
    const i=r.querySelector("input"); i.hidden=x.v!=="fix"; r.querySelector(".err").hidden=x.v!=="fix"||good(i.value);
    if(r.dataset.lang===lang){all++; if(x.v&&(x.v!=="fix"||good(i.value)))n++}});
  document.querySelectorAll("[data-tab]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.tab===lang));
  document.querySelectorAll(".card").forEach(c=>c.hidden=c.dataset.lang!==lang);
  $("count").textContent=n+" of "+all+" checked";
}
rows.forEach(r=>{const id=r.dataset.id,i=r.querySelector("input"); i.value=(m[id]||{}).t??r.dataset.text;
  i.addEventListener("input",()=>{m[id]={...m[id],t:i.value};save()});
  r.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{m[id]={...m[id],v:b.dataset.v};save();if(b.dataset.v==="fix")i.focus()}))});
document.querySelectorAll("[data-tab]").forEach(b=>b.addEventListener("click",()=>{lang=b.dataset.tab;paint();scrollTo(0,0)}));
const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
$("export").addEventListener("click",()=>{
  const out=["id,verdict,text"];
  rows.filter(r=>r.dataset.lang===lang).forEach(r=>{const x=m[r.dataset.id]; if(!x||!x.v)return;
    const t=x.v==="fix"?r.querySelector("input").value.trim():r.dataset.text; if(x.v==="fix"&&!good(t))return;
    out.push([r.dataset.id,x.v,t].map(q).join(","))});
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob(["﻿"+out.join("\n")],{type:"text/csv"}));
  a.download="wordings_"+(lang==="si"?"sinhala":"tamil")+".csv"; a.click()});
paint();
"""
KIND_TITLES = {"invoice_number": "12-digit invoice and document numbers (look like a NIC)",
               "tracking_number": "Tracking numbers (look like a phone number)",
               "date_number": "Dates written as numbers", "product_code": "Product codes",
               "order_number_card": "16-digit order numbers (look like a card)",
               "batch_code_plate": "Batch codes (look like a number plate)",
               "receipt_number_account": "Receipt numbers (look like a bank account)"}
STYLE = {"si": "Sinhala", "ta": "Tamil", "si-en": "Sinhala + English", "si-rom": "Singlish",
         "ta-en": "Tamil + English", "ta-rom": "Tanglish"}


def render(rows: list[dict]) -> str:
    from .negatives import value_for
    esc, rng, body = html.escape, random.Random(7), []
    for lang in ("si", "ta"):
        for kind, title in KIND_TITLES.items():
            mine = [r for r in rows if r["kind"] == kind and get_variety(r["variety"]).lang == lang]
            if not mine:
                continue
            body.append(f'<section class="card" data-lang="{lang}"><h2 style="margin-top:0">{esc(title)}</h2>')
            for meaning in dict.fromkeys(r["meaning"] for r in mine):
                value = value_for(kind, rng)
                body.append(f'<p class="mean">Meaning: {esc(meaning)}</p>')
                for r in (r for r in mine if r["meaning"] == meaning):
                    shown = esc(r["text"]).replace("{X}", f"<b>{esc(value)}</b>")
                    body.append(
                        f'<div class="row" data-id="{esc(r["id"])}" data-lang="{lang}" data-text="{esc(r["text"])}">'
                        f'<div class="v">{STYLE[r["variety"]]}</div><div class="t" lang="{lang}">{shown}</div>'
                        '<div class="ctl"><button data-v="ok">Good</button><button data-v="fix">Fix</button>'
                        '<button data-v="remove">Remove</button></div>'
                        f'<input aria-label="Corrected sentence" lang="{lang}" hidden>'
                        '<div class="err" hidden>Keep {X} in the sentence once: it is where the number goes.</div></div>')
            body.append("</section>")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Check new sentences</title><style>{CSS}</style></head><body>'
            '<header><h1>Check new sentences</h1><button data-tab="si">Sinhala and Singlish</button>'
            '<button data-tab="ta">Tamil and Tanglish</button><span id="count" aria-live="polite"></span>'
            '<button id="export">Save as CSV</button></header><main><p class="help">Would a Sri Lankan user really write this? '
            'Press Good, Fix (then correct the sentence and keep {X}) or Remove. The highlighted number is only an example. '
            'Your answers are kept in this browser. Save one CSV for each language.</p>'
            + "".join(body) + f"</main><script>{JS}</script></body></html>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", action="store_true", help="write the review page")
    ap.add_argument("--apply", type=Path, nargs="+", metavar="CSV", help="record the reviewer's answers")
    args = ap.parse_args(argv)
    rows = load()
    if args.apply:
        rows, n = apply_review(rows, [a for p in args.apply for a in load(p)])
        print("answers:", dict(n))
    bad = problems(rows)
    if args.apply and not bad:
        save(rows)
    print(f"{len(rows)} wordings, {sum(r['needs_review'] != 'no' for r in rows)} waiting for review, {len(bad)} problems")
    for b in bad:
        print("  ", b)
    if args.review and not bad:
        out = data_root() / "review" / "wordings_review.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(rows), encoding="utf-8")
        print("review page:", out)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
