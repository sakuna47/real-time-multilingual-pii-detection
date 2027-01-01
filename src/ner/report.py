"""Report pages for people: data analysis (EDA), preprocessing and XLM-R results, as HTML.

    python -m src.ner.report              # -> data/results/report/{1_eda,2_preprocessing,3_results,4_final_test,5_ablation}.html
    python -m src.ner.report 4_final_test # only this page

Every number about the data and the scores is read from data/splits, data/validated and data/results/ner. The pages
hold counts and scores only, no record text. Page 3 is from validate; page 4 shows the one final test score,
and page 5 the ablation (src.detect.ablation).
"""

from __future__ import annotations

import html
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from ..common.paths import REPO_ROOT, data_root
from ..pii_data.record import iter_jsonl, training_label
from .data import MAX_LEN, STRIDE
from .errors import load_predictions
from .predict import score

TITLE = "Real-Time PII Detection and Masking in AI Prompts for Sri Lankan Users"
MIN_SCORE = 0.9      # tried on validate only; the merger will set the final limit
SPLITS = {"Train": "train", "Validate": "dev", "Test": "test"}
STYLES = {"si": "Sinhala", "ta": "Tamil", "si-en": "Sinhala + English", "ta-en": "Tamil + English",
          "si-rom": "Singlish (Sinhala in English letters)", "ta-rom": "Tanglish (Tamil in English letters)"}
TYPES = {"PERSON": "Person name", "EMAIL": "Email", "ADDRESS": "Address", "PHONE": "Phone", "LOCATION": "Location",
         "NIC": "NIC number", "USERNAME": "Username", "BANK_ACCOUNT": "Bank account", "ID_NUMBER": "Passport / licence / other ID",
         "CREDIT_CARD": "Credit card", "PASSWORD": "Password", "DOB": "Date of birth", "VEHICLE_NUMBER": "Vehicle number",
         "IP_ADDRESS": "IP address"}
SOURCES = {"nvidia/Nemotron-PII": "Nemotron-PII (translated)", "allenai/WildChat-1M": "WildChat (real chat prompts)",
           "CohereLabs/aya_dataset": "Aya (Sinhala / Tamil prompts)", "ai4privacy/pii-masking-300k": "AI4Privacy (translated)",
           "RukDias/SinMix2Mono": "SinMix2Mono (Singlish)",
           "NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset": "NLPC-UOM (Sinhala-English social media)"}
CSS = """
*{box-sizing:border-box}body{margin:0;background:#fff;color:#191919;font:17px/1.5 "Segoe UI",system-ui,sans-serif;width:1400px;padding:44px 52px}
h1{font-size:32px;line-height:1.25;margin:0 0 4px}h2{font-size:20px;margin:0 0 4px}.sub{color:#666;margin:0 0 26px}
.row{display:flex;gap:44px;margin-bottom:34px}.row>div{flex:1;min-width:0}.note{color:#666;font-size:15px;margin:0 0 12px}
.tile b{display:block;font-size:38px;line-height:1.2;font-weight:600}.tile{border-top:1px solid #dcdcdc;padding-top:12px;color:#666}
.tile b{color:#191919}table{border-collapse:collapse;width:100%}th{text-align:left;color:#666;font-weight:600;font-size:15px}
td,th{padding:8px 12px 8px 0;border-bottom:1px solid #e6e6e6;vertical-align:top}.n{text-align:right;font-variant-numeric:tabular-nums}
tr.main td{background:#eaf3fe;font-weight:600}td:first-child,th:first-child{padding-left:8px}td:last-child,th:last-child{padding-right:8px}
.bar{display:grid;grid-template-columns:var(--w,235px) 1fr;gap:12px;align-items:center;height:30px}.bar>span{text-align:right;font-size:16px}
.bar i{display:inline-block;height:16px;background:#257de0;border-radius:0 4px 4px 0;vertical-align:middle;margin-right:8px}
.bar em{font-style:normal;color:#666;font-size:15px;font-variant-numeric:tabular-nums}
.cols{display:flex;align-items:flex-end;gap:8px;height:170px;border-bottom:1px solid #cfcfcf}.cols div{flex:1;text-align:center;font-size:14px;color:#666}
.cols i{display:block;width:24px;margin:4px auto 0;background:#257de0;border-radius:4px 4px 0 0}.x{display:flex;gap:8px;font-size:13px;color:#666}
.x span{flex:1;text-align:center}ol,ul{margin:6px 0 0;padding-left:22px}li{margin-bottom:8px}footer{color:#666;font-size:15px;border-top:1px solid #e6e6e6;padding-top:14px}
"""


def page(heading: str, sub: str, body: str, foot: str) -> str:
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(heading)}</title><style>{CSS}</style>'
            f"<h1>{html.escape(heading)}</h1><p class=sub>{html.escape(sub)}</p>{body}<footer>{foot}</footer></html>")


def table(head: list[str], rows: list[list], numeric: set[int] = frozenset(), main: set[int] = frozenset()) -> str:
    cell = lambda tag, i, v: f"<{tag}{' class=n' if i in numeric else ''}>{v}</{tag}>"  # noqa: E731
    return ("<table><tr>" + "".join(cell("th", i, h) for i, h in enumerate(head)) + "</tr>" +
            "".join(f"<tr{' class=main' if j in main else ''}>" + "".join(cell("td", i, v) for i, v in enumerate(r)) + "</tr>"
                    for j, r in enumerate(rows)) + "</table>")


def bars(items: list[tuple[str, int]], width: int = 235) -> str:
    top = max(n for _, n in items)
    return "".join(f'<div class=bar style="--w:{width}px"><span>{k}</span><div><i style="width:{78 * n / top:.1f}%"></i>'
                   f"<em>{n:,}</em></div></div>" for k, n in items)


def histogram(lengths: list[int]) -> str:
    edges = [0, 100, 200, 400, 600, 800, 1000, 10**9]
    names = ["under 100", "100-199", "200-399", "400-599", "600-799", "800-999", "1000+"]
    share = [100 * sum(a <= n < b for n in lengths) / len(lengths) for a, b in zip(edges, edges[1:])]
    return ('<div class=cols>' + "".join(f"<div>{'<1' if 0 < s < .5 else round(s)}%<i style='height:{s * 1.8:.0f}px'></i></div>" for s in share) +
            "</div><div class=x>" + "".join(f"<span>{n}</span>" for n in names) + "</div>")


def eda() -> str:
    recs = {k: list(iter_jsonl(data_root() / "splits" / "sri_lankan" / f"{f}.jsonl")) for k, f in SPLITS.items()}
    every = [r for v in recs.values() for r in v]
    pii, neg = [r for r in every if r["spans"]], [r for r in every if not r["spans"]]
    types = Counter(training_label(s, "xlmr") or s["label"] for r in every for s in r["spans"])
    styles = Counter(r["ext"]["variety"] for r in every)
    src = Counter(r["origin"]["dataset"] for r in every)
    med = lambda rs: round(statistics.median(len(r["text"]) for r in rs))  # noqa: E731
    both = sum(bool(r["spans"]) and bool(r["distractors"]) for r in every)
    mixed = json.loads((data_root() / "splits" / "sri_lankan_mixed" / "manifest.json").read_text(encoding="utf-8"))["files"]
    added = mixed["train.jsonl"]["records"] - len(recs["Train"])
    named = sum("found_name" in (s.get("source_labels") or []) for r in every for s in r["spans"])
    top, low = types.most_common()[0], types.most_common()[-1]
    tiles = "".join(f"<div class=tile><b>{n}</b>{t}</div>" for n, t in (
        (f"{len(every):,}", "prompts in the dataset"), (f"{sum(types.values()):,}", "labelled personal values"),
        (len(types), "types of personal data"), (len(styles), "language styles")))
    split_rows = [[k, *(f"{n:,}" for n in (sum(bool(r["spans"]) for r in v), sum(not r["spans"] for r in v), len(v)))]
                  for k, v in recs.items()] + [["Total", f"{len(pii):,}", f"{len(neg):,}", f"{len(every):,}"]]
    body = f"""<div class=row>{tiles}</div>
<div class=row><div><h2>Personal data types</h2><p class=note>Number of labelled values, all splits</p>{bars([(TYPES[k], n) for k, n in types.most_common()])}</div>
<div><h2>Language styles</h2><p class=note>Number of prompts, all splits</p>{bars([(STYLES[k], n) for k, n in styles.most_common()], 290)}
<h2 style="margin-top:26px">Data splits</h2>{table(["Split", "With personal data", "Look-alike numbers only", "Total"], split_rows, {1, 2, 3}, {3})}</div></div>
<div class=row><div><h2>Prompt length: with personal data</h2><p class=note>Characters per prompt, share of {len(pii):,} prompts. Median {med(pii)}</p>{histogram([len(r["text"]) for r in pii])}</div>
<div><h2>Prompt length: look-alike numbers only</h2><p class=note>Characters per prompt, share of {len(neg):,} prompts. Median {med(neg)}</p>{histogram([len(r["text"]) for r in neg])}</div></div>
<div class=row><div><h2>Where the text comes from</h2>{table(["Public source", "Prompts"], [[SOURCES[k], f"{n:,}"] for k, n in src.most_common()], {1})}</div>
<div><h2>What the analysis showed</h2><ul>
<li><b>Style gap:</b> prompts with personal data are about {med(pii) / med(neg):.0f} times longer, and {"no prompt had" if not both else f"only {both} prompts had"} both personal data and a look-alike number. The first model learned this as a shortcut, so {added:,} mixed prompts were added to train.</li>
<li><b>Class imbalance:</b> {TYPES[top[0]].lower()}s appear {top[1] / low[1]:.0f} times more often than {TYPES[low[0]]}es, so every type is scored on its own and macro F1 is reported too.</li>
<li><b>Several values per prompt:</b> {statistics.mean(len(r["spans"]) for r in pii):.1f} on average in prompts with personal data.</li>
</ul></div></div>"""
    return page("Dataset analysis (EDA)", TITLE, body,
                f"The labelled personal values are synthetic and generated in code, except {named:,} names that were already in the source texts. A look-alike number is harmless but shaped like personal data, "
                "for example a tracking number that looks like a phone number.")


def preprocessing() -> str:
    status = Counter(r["validation"]["status"] for p in (data_root() / "validated" / "sri_lankan").rglob("*.jsonl")
                     if not p.name.endswith("rejected.jsonl") for r in iter_jsonl(p))
    failed, checked = status["auto_failed"], sum(status.values())
    removed = sum(bool(x.strip()) and not x.startswith("#")
                  for x in (REPO_ROOT / "configs" / "excluded_sources.txt").read_text(encoding="utf-8").splitlines())
    mixed = json.loads((data_root() / "splits" / "sri_lankan_mixed" / "manifest.json").read_text(encoding="utf-8"))["files"]
    train = json.loads((data_root() / "splits" / "sri_lankan" / "manifest.json").read_text(encoding="utf-8"))["files"]["train.jsonl"]["records"]
    folder = data_root() / "splits" / "sri_lankan"
    near = json.loads((folder / "near_copies.json").read_text(encoding="utf-8"))["near_copies_in_train"]
    named = sum("found_name" in (s.get("source_labels") or []) for f in SPLITS.values() for r in iter_jsonl(folder / f"{f}.jsonl") for s in r["spans"])
    a = [["1", "Label mapping", "The source datasets use different label names. All are mapped to one set of 14 types.", "One consistent target"],
         ["2", "Unicode normalisation (NFC)", "The same Sinhala or Tamil letter can be stored in several ways. All text is stored in one form; joiners needed for Sinhala letters are kept.", "Same word, same characters"],
         ["3", "Masking and translation", "Personal values become placeholders such as {PHONE_1}. The text is translated to Sinhala or Tamil, and part of it is code-mixed or romanised.", "Labelled source values are replaced before translation"],
         ["4", "Synthetic Sri Lankan values", "Placeholders are filled by code with valid NIC, phone, bank, name and address formats. The position of each value is saved.", "Exact labels with synthetic values"],
         ["5", "Quality checks", f"Format of NIC, phone, email, card and bank values, correct script, level of code-mixing, leftover placeholders, duplicate text. {failed:,} of {checked:,} records failed and were left out. A person has checked {status['human_verified']} of the rest so far.", "Remove broken records"],
         ["6", "Privacy clean-up", f"{removed} source records with real-looking identifiers were removed.", "Ethics"],
         ["7", "Hard negatives and mixed prompts", f"Harmless look-alike numbers were added. {mixed['train.jsonl']['records'] - train:,} extra train prompts hold personal data, a look-alike, both or neither.", "Learn from context, not from number shape"],
         ["8", "Grouped train / validate / test split", "All versions of one source text stay in the same split. Look-alike sentences in validate and test are worded differently from train.", "Avoid data leakage"],
         ["9", "Missing names", f"An LLM listed possible unlabelled names. After rules and a manual check of the doubtful ones, {named:,} names were labelled.", "A missing label teaches the model to ignore a name"],
         ["10", "Near copies", f"{near:,} train prompts worded almost like a validate or test prompt were removed.", "Avoid data leakage"]]
    b = [["11", "Sub-word tokenisation", "XLM-RoBERTa's own SentencePiece tokenizer.", "Handles Sinhala, Tamil and English together"],
         ["12", "BIO token labels", "Every sub-word is tagged B- (begins), I- (inside) or O (outside): 12 types, 25 classes.", "Endings are often joined to a value in Sinhala and Tamil"],
         ["13", "Sliding windows", f"Long prompts are cut into windows of {MAX_LEN} tokens that overlap by {STRIDE}.", "Nothing at the end of a long prompt is lost"],
         ["14", "Padding and attention mask", "Prompts in one batch are padded to the same length, and the padding is ignored.", "Batch training"]]
    c = [["Lower-casing", "Capital letters matter in names, passwords and NIC endings (V / X)"],
         ["Removing punctuation or numbers", "Emails, phone numbers and dates are made of them"],
         ["Stop-word removal, stemming", "Words such as \"my number is\" are the context the model needs"]]
    body = f"""<div class=row><div><h2>Building the dataset</h2>{table(["", "Step", "What was done", "Why"], a)}</div></div>
<div class=row><div><h2>Preparing the model input (XLM-RoBERTa)</h2>{table(["", "Step", "What was done", "Why"], b)}</div></div>
<div class=row><div><h2>Common steps we did not use, on purpose</h2>{table(["Step", "Reason"], c)}</div></div>"""
    return page("Preprocessing methods", TITLE, body,
                "The regex layer has its own clean-up: Sinhala and Tamil digits, full-width characters, unusual spaces and dashes, and invisible characters are converted before matching.")


def results() -> str:
    folder = data_root() / "results"
    load = lambda n: json.loads((folder / n).read_text(encoding="utf-8"))  # noqa: E731
    recs = {"validate": list(iter_jsonl(data_root() / "splits" / "sri_lankan" / "dev.jsonl")),
            "validate_mixed": list(iter_jsonl(data_root() / "splits" / "sri_lankan_mixed" / "validate_mixed.jsonl"))}

    def scored(model: str, split: str, limit: float) -> dict:
        """Scores from saved predictions, keeping only answers the model is at least `limit` sure of."""
        saved = load_predictions(folder / "ner" / "predictions" / f"{model}_{split}.jsonl")
        got = score(recs[split], [[s for s in saved[r["id"]] if s["score"] >= limit] for r in recs[split]])
        if not limit and got["micro"] != load(f"ner/{model}_{split}_names.json")["micro"]:
            raise ValueError(f"{model}_{split}: saved predictions do not match the Colab score; predict again")
        return got

    runs = {(m, x): (scored(m, "validate", x), scored(m, "validate_mixed", x)) for m in ("xlmr_b2", "xlmr_b3") for x in (0, MIN_SCORE)}
    new, newm = runs["xlmr_b3", MIN_SCORE]
    rx = load("l1_regex_v2_validate.json")["hard_negatives"]
    from ..detect.regex_engine import detect
    looks = [any(x.start < d["end"] and d["start"] < x.end for x in detect(r["text"]))
             for r in recs["validate_mixed"] for d in r["distractors"]]
    rate = lambda k, n: f"{100 * k / n:.1f}% <span style='color:#666;font-weight:400'>({k} of {n})</span>"  # noqa: E731
    neg = lambda r: rate(r["hard_negatives"]["with_detection"], r["hard_negatives"]["records"])  # noqa: E731
    mix = lambda r: rate(r["mixed"]["flagged"], r["mixed"]["lookalikes"])  # noqa: E731
    f = lambda x: f"{x:.3f}"  # noqa: E731
    names = {"xlmr_b2": "XLM-RoBERTa, before the missing names were added", "xlmr_b3": "XLM-RoBERTa, trained on corrected names"}
    compare = [["Regex rules only", *["n/a *"] * 4, rate(rx["with_detection"], sum(int(v.split("/")[1]) for v in rx["by_kind"].values())), rate(sum(looks), len(looks))]]
    compare += [[names[m] + (f", score limit {x}" if x else ""), f(v["micro"]["precision"]), f(v["micro"]["recall"]), f(v["micro"]["f1"]),
                 f(w["micro"]["f1"]), neg(v), mix(w)] for (m, x), (v, w) in runs.items()]
    rows = [[TYPES[k], f"{v['tp'] + v['fn']:,}", f(v["precision"]), f(v["recall"]), f(v["f1"]), f(newm["by_type"][k]["f1"])]
            for k, v in sorted(new["by_type"].items(), key=lambda x: -x[1]["f1"])]
    rows.append(["All types together (micro)", f"{new['micro']['tp'] + new['micro']['fn']:,}", *(f(new["micro"][x]) for x in ("precision", "recall", "f1")), f(newm["micro"]["f1"])])
    rows.append(["Average over types (macro F1)", "", "", "", f(new["macro_f1"]), f(newm["macro_f1"])])
    style = [[STYLES[k], f(v["f1"]), f(newm["by_variety"][k]["f1"])] for k, v in sorted(new["by_variety"].items(), key=lambda x: -x[1]["f1"])]
    setup = json.loads((data_root() / "models" / "xlmr_b3" / "training.json").read_text(encoding="utf-8"))
    cfg = setup["config"]
    info = [["Base model", "XLM-RoBERTa base"], ["Stage A", "English PII data, 1 epoch"],
            ["Stage B", f"Sri Lankan data, {setup['train_records']:,} prompts, {cfg['epochs']} epochs"],
            ["Settings", f"batch {cfg['batch_size']}, learning rate {cfg['lr']:g}"], ["Hardware", "Google Colab, T4 GPU"]]
    body = f"""<div class=row><div><h2>Model comparison</h2>{table(["Model", "Precision", "Recall", "F1", "F1, mixed", "False alarms: look-alike alone", "False alarms: mixed prompts"], compare, {1, 2, 3, 4, 5, 6}, {4})}
<p class=note style="margin-top:10px">False alarm = a harmless look-alike number marked as personal data (lower is better). * Not comparable: the regex layer covers only the types with a fixed format, such as NIC, phone and email. Score limit: answers the model is less than {MIN_SCORE:.0%} sure of are dropped.</p></div></div>
<div class=row><div style="flex:1.45"><h2>Results per type, corrected names with score limit {MIN_SCORE}</h2>{table(["Personal data type", "Values", "Precision", "Recall", "F1", "F1, mixed"], rows, {1, 2, 3, 4, 5}, {len(rows) - 2, len(rows) - 1})}</div>
<div><h2>Results per language style</h2>{table(["Language style", "F1", "F1, mixed"], style, {1, 2})}
<h2 style="margin-top:28px">Training setup</h2>{table(["", ""], info).replace("<tr><th></th><th></th></tr>", "")}</div></div>"""
    return page("XLM-RoBERTa results on the validate set", TITLE, body,
                f"Validate: {new['records']:,} prompts. Mixed validate: {newm['records']:,} extra prompts with personal data, a look-alike number, both or neither. "
                "A value counts as correct only if its start, end and type are all exact. These are validate results, so slightly optimistic: "
                "the best epoch and the score limit were chosen on this data. The test set is not scored yet.")


def final_test() -> str:
    """The one final test score (src.detect.final_test) and the ready-made tools on the same prompts."""
    folder = data_root() / "results"
    load = lambda n: json.loads((folder / n).read_text(encoding="utf-8"))  # noqa: E731
    final, tools, before, speed = load("test/final.json"), load("test/baselines.json"), load("merge_xlmr_b3.json"), load("baselines/speed_and_ablation.json")
    f = lambda x: f"{x:.3f}"  # noqa: E731
    test, mixed, val = final["test"]["merged"], final["test_mixed"]["merged"], before["validate"]["merged"]
    names = {"merged": "Our detector (regex + XLM-R)", "xlmr": "XLM-R alone", "gliner": "GLiNER", "regex": "Regex alone", "presidio": "Presidio", "spacy": "spaCy"}
    systems, on_mixed = tools["test"]["systems"], tools["test_mixed"]["systems"]
    if round(systems["merged"]["micro"]["f1"], 3) != round(test["micro"]["f1"], 3):
        raise ValueError("the two score files do not agree")
    order = sorted(names, key=lambda k: -systems[k]["micro"]["f1"])

    def flagged(k: str) -> tuple[int, int]:
        x = systems[k]["prompts"]
        return x["fp"], x["fp"] + x["tn"]

    chart = "".join(f'<div class=bar style="--w:290px;height:38px"><span>{names[k]}</span><div><i style="height:22px;width:{85 * systems[k]["micro"]["f1"]:.1f}%'
                    f'{"" if k == "merged" else ";background:#9a9a9a"}"></i><em style="color:#191919;font-size:17px">{f(systems[k]["micro"]["f1"])}</em></div></div>' for k in order)
    compare = [[names[k], f(m["precision"]), f(m["recall"]), f(m["f1"]), f(systems[k]["overlap"]["f1"]), f(on_mixed[k]["micro"]["f1"]),
                f"{flagged(k)[0] / flagged(k)[1]:.0%} <span style='color:#666;font-weight:400'>({flagged(k)[0]})</span>"] for k in order for m in [systems[k]["micro"]]]
    rows = [[TYPES[k], f"{v['tp'] + v['fn']:,}", f(v["precision"]), f(v["recall"]), f(v["f1"]), f(val["by_type"][k]["f1"])]
            for k, v in sorted(test["by_type"].items(), key=lambda x: -x[1]["f1"])]
    rows.append(["All types together (micro)", f"{test['micro']['tp'] + test['micro']['fn']:,}", *(f(test["micro"][x]) for x in ("precision", "recall", "f1")), f(val["micro"]["f1"])])
    rows.append(["Average over types (macro F1)", "", "", "", f(test["macro_f1"]), f(val["macro_f1"])])
    style = [[STYLES[k], f(v["f1"]), f(val["by_variety"][k]["f1"])] for k, v in sorted(test["by_variety"].items(), key=lambda x: -x[1]["f1"])]
    span = lambda r: "{:.3f} to {:.3f}".format(*r["f1_95"])  # noqa: E731
    ms = speed["latency_ms_60_validate_prompts"]
    fast = [[names[k], f"{ms[j]['median']:,.0f} ms", f"{ms[j]['p95']:,.0f} ms"] for k, j in (("spacy", "spacy"), ("presidio", "presidio"), ("merged", "ours"), ("gliner", "gliner"))]
    bad, clean = flagged("merged")
    missed, values = test["values_missed_completely"]["n"], test["micro"]["tp"] + test["micro"]["fn"]
    tile = lambda big, small: f"<div class=tile><b>{big}</b>{small}</div>"  # noqa: E731
    body = f"""<div class=row>{tile(f(test["micro"]["f1"]), f"F1 on {test['records']:,} test prompts<br>95% interval {span(test)}")}
{tile(f(mixed["micro"]["f1"]), f"F1 on {mixed['records']:,} mixed prompts with look-alike numbers<br>95% interval {span(mixed)}")}
{tile(f"{missed / values:.1%}", f"of personal values missed completely<br>({missed} of {values:,})")}
{tile(f"{bad / clean:.1%}", f"of clean prompts wrongly flagged<br>({bad} of {clean})")}</div>
<div class=row><div><h2>F1 on the same {test["records"]:,} test prompts</h2>{chart}</div></div>
<div class=row><div><h2>Comparison in detail</h2>{table(["Detector", "Precision", "Recall", "F1", "F1, partly right counts", "F1, mixed prompts", f"Clean prompts flagged, of {clean}"], compare, {1, 2, 3, 4, 5, 6}, {0})}
<p class=note style="margin-top:10px">Here NIC and other ID numbers count as one type for every detector, because the ready-made tools have no name for an NIC. Regex covers 6 of the 14 types and XLM-R 12.
GLiNER, Presidio and spaCy were not made for Sinhala or Tamil, and our model was trained on data of the same kind as the test set.</p></div></div>
<div class=row><div style="flex:1.45"><h2>Our detector per type</h2>{table(["Personal data type", "Values", "Precision", "Recall", "F1", "F1, validate"], rows, {1, 2, 3, 4, 5}, {len(rows) - 2, len(rows) - 1})}</div>
<div><h2>Our detector per language style</h2>{table(["Language style", "F1", "F1, validate"], style, {1, 2})}
<h2 style="margin-top:28px">Time for one prompt, PC without a GPU</h2>{table(["Detector", "Typical", "Slowest 5% from"], fast, {1, 2}, {2})}
<h2 style="margin-top:28px">Check of the test labels</h2><p style="margin:0">Two native speakers each checked the labels of 50 test prompts. The Sinhala speaker accepted 144 of 145 labels and the Tamil speaker 147 of 147. They saw our labels while checking.</p></div></div>"""
    return page("Final results on the test set", TITLE, body,
                "A value counts as correct only if its start, end and type are all exact, unless the column says otherwise. The test set was locked before this scoring, and the full detector was scored on it once. The regex rules alone had been scored on the test set before, in two versions; the model, "
                "the score limits and the merging rules were chosen on train and validate. <b>Limit:</b> the test prompts come from the same generation process as the training data, "
                "so these scores do not yet show how the detector works on real users' messages. Times were measured on 60 validate prompts.")


def ablation() -> str:
    """The configurations of the methodology chapter side by side (src.detect.ablation)."""
    d = json.loads((data_root() / "results" / "test" / "ablation.json").read_text(encoding="utf-8"))
    cols, names = d["columns"], d["names"]
    heads = {"english": "English", "nic_phone": "NIC and phone", "mixed_script": "Code-mixed and romanised", "test": "Whole test set", "test_mixed": "Mixed with look-alikes"}
    grey = "<br><span style='color:#666;font-weight:400;font-size:14px'>"

    def cell(column: str, k: str) -> str:
        x = cols[column]["systems"].get(k)
        return f"{x['f1']:.3f}{grey}{x['f1_95'][0]:.3f} to {x['f1_95'][1]:.3f}</span>" if x else "not run yet"

    shown = [k for k in names if k != "hybrid"] + ["hybrid"]
    matrix = [[names[k], *(cell(c, k) for c in heads)] for k in shown]
    sizes = ["Prompts / values", *(f"{cols[c]['prompts']:,} / {cols[c]['values']:,}" for c in heads)]

    def flagged(column: str, k: str) -> str:
        x = cols[column]["systems"].get(k)
        return f"{x['clean_flagged'] / x['clean']:.1%} ({x['clean_flagged']})" if x else "-"

    more = [[names[k], *(f"{x[m]:.3f}" for m in ("precision", "recall", "f1")), flagged("test", k), flagged("test_mixed", k)] for k in shown if (x := cols["test"]["systems"].get(k))]

    def tests(column: str) -> list[list[str]]:
        return [[f"{names[t['a']]} against {names[t['b']]}", f"{t['difference']:+.3f}", f"{t['d_95'][0]:+.3f} to {t['d_95'][1]:+.3f}",
                 "yes" if t["p_holm"] < .05 else "no", "under .001" if t["p_holm"] < .001 else f"{t['p_holm']:.3f}"] for t in d["tests"] if t["column"] == column]

    head = ["Comparison", "F1 difference", "95% interval", "Significant", "p (Holm)"]
    missing = f"<p class=note><b>Not complete:</b> no answers yet for {', '.join(names[k] for k in d['missing'])}.</p>" if d["missing"] else ""
    body = f"""<div class=row><div><h2>F1 of every configuration</h2><p class=note>Under each score: 95% bootstrap interval</p>{missing}{table(["Configuration", *heads.values()], [*matrix, sizes], {1, 2, 3, 4, 5}, {len(shown) - 1})}</div></div>
<div class=row><div><h2>Precision, recall and false warnings on the test set</h2>{table(["Configuration", "Precision", "Recall", "F1", "Clean prompts flagged, test", "Clean prompts flagged, mixed"], more, {1, 2, 3, 4, 5}, {len(more) - 1})}</div></div>
<div class=row><div><h2>Differences on the whole test set</h2>{table(head, tests("test"), {1, 2, 4})}</div></div>
<div class=row><div><h2>Differences on the English prompts</h2>{table(head, tests("english"), {1, 2, 4})}</div></div>"""
    return page("Ablation: what does each part add?", TITLE, body,
                f"A value counts as correct only if its start, end and type are all exact; NIC and other ID numbers count as one type for every configuration. Differences: paired bootstrap, {d['rounds']:,} rounds, "
                f"Holm correction over all {len(d['tests'])} comparisons; {2 * len(d['tests']) / (d['rounds'] + 1):.3f} is the smallest p this can show. Score limits were chosen on train or validate, never on test. English: AI4Privacy prompts that were held out from training; the other columns come from "
                "the Sri Lankan test set, which has no English prompts. Configuration 8 of the methodology (implicit PII) was not built.")


def main(argv: list[str] | None = None) -> int:
    only = set(sys.argv[1:] if argv is None else argv)
    out = data_root() / "results" / "report"
    out.mkdir(parents=True, exist_ok=True)
    for name, build in (("1_eda", eda), ("2_preprocessing", preprocessing), ("3_results", results), ("4_final_test", final_test), ("5_ablation", ablation)):
        if only and name not in only:
            continue
        Path(out / f"{name}.html").write_text(build(), encoding="utf-8")
        print(out / f"{name}.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
