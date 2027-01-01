"""The ablation of the methodology chapter: what does each part of the detector add?

    python -m src.detect.ablation predict xlmr_a english_validate --part 1/2     # answers that are still missing, 2/2 beside it
    python -m src.detect.ablation report                                         # -> data/results/test/ablation.json

1 Presidio   2 spaCy   3 regex   4 XLM-R trained on English only (stage A)   5 XLM-R after stage B   6 GLiNER
7 regex + XLM-R + GLiNER   and `hybrid` = regex + XLM-R, the system that is used. 8 (implicit PII) is not built.

Columns: `english` = AI4Privacy prompts held out from training (no English prompts are in the Sri Lankan test set; the 14 types there are
only partly labelled), `nic_phone` = only NIC and phone numbers on the whole test set, `mixed_script` = its code-mixed and romanised
prompts, `test` = all of it, `test_mixed` = PII and look-alike numbers together.

Rules
- Nothing is chosen on test. Tools have the score limits of src.detect.baselines (from train); those of stage A and of GLiNER inside 7 are
  chosen here on validate. The hybrid is the version of the final test score (merger 1.0): the password rule of 1.1 came after it.
- NIC and other ID numbers count as one type for every system, as in src.detect.baselines. A span must be exact in start, end and type.
- F1 has a 95% bootstrap interval. Differences: paired bootstrap over the same prompts, whole groups at once; Holm correction over all tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..common.paths import data_root
from ..common.runinfo import git_commit, utc_now
from ..pii_data.record import iter_jsonl
from ..validate.refresh_test import require_frozen
from .baselines import FILES, above, one_id_type, renamed, saved_answers
from .evaluate import prf
from .evaluate_merge import ALONE, as_spans, gold_all
from .merge import merge
from .regex_engine import detect

STAGE_A, STAGE_B = "xlmr_a", "xlmr_b3"
TOOLS = ("presidio", "spacy", "gliner")
GRID = (0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99)
NAMES = {"presidio": "1 Presidio", "spacy": "2 spaCy", "regex": "3 Regex only", "stage_a": "4 XLM-R, English only", "xlmr": "5 XLM-R, English + Sri Lankan",
         "gliner": "6 GLiNER, zero-shot", "all_three": "7 Regex + XLM-R + GLiNER", "hybrid": "Regex + XLM-R (used)"}
COLUMNS = {"english": "english_validate", "nic_phone": "test", "mixed_script": "test", "test": "test", "test_mixed": "test_mixed"}
ROUNDS = 10_000
Span = tuple[int, int, str]


def add(ours: list[dict], more: list[dict]) -> list[dict]:
    """Our answers, and those of the other tool that do not overlap them."""
    return ours + [s for s in more if all(s["end"] <= o["start"] or o["end"] <= s["start"] for o in ours)]


def regex_candidates(text: str) -> list:
    """The regex layer as it was scored in the final test, before the rule for simple passwords."""
    return [d for d in detect(text, 0) if d.label != "PASSWORD"]


def model_answers(model: str, split: str) -> dict[str, list[dict]] | None:
    """The saved answers, from one file or from parts; None when some prompts have no answer."""
    from .final_test import saved
    whole = data_root() / "results" / "ner" / "predictions" / f"{model}_{split}.jsonl"
    rows = {r["id"]: r["spans"] for r in iter_jsonl(whole)} if whole.exists() else saved(split, model)
    return rows if rows and all(r["id"] in rows for r in load(split)) else None


def load(split: str) -> list[dict]:
    require_frozen(split)
    return list(iter_jsonl(data_root() / "splits" / FILES[split]))


def systems(split: str, limits: dict[str, float]) -> dict[str, list[list[dict]]]:
    """{system: answers per prompt}. A system without all its answers is left out."""
    records, out = load(split), {}
    tools = {t: {i: x["spans"] for i, x in saved_answers(t, split).items()} for t in TOOLS}
    for t in TOOLS:
        if all(r["id"] in tools[t] for r in records):
            out[t] = [above(tools[t][r["id"]], limits[t]) for r in records]
    a, b = model_answers(STAGE_A, split), model_answers(STAGE_B, split)
    found = [regex_candidates(r["text"]) for r in records]
    out["regex"] = [as_spans(merge(r["text"], f, None)) for r, f in zip(records, found)]
    if a:
        out["stage_a"] = [above(a[r["id"]], limits["stage_a"]) for r in records]
    if b:
        out["xlmr"] = [above(b[r["id"]], ALONE) for r in records]
        out["hybrid"] = [as_spans(merge(r["text"], f, b[r["id"]])) for r, f in zip(records, found)]
        if "gliner" in out:
            out["all_three"] = [add(h, above(tools["gliner"][r["id"]], limits["all_three"])) for r, h in zip(records, out["hybrid"])]
    return {k: out[k] for k in NAMES if k in out}


def sets(column: str, records: list[dict], found: list[list[dict]]) -> tuple[list[set[Span]], list[set[Span]]]:
    """(gold, answers) per prompt. For `nic_phone` other values do not count, and neither does another ID number that was found: it is one type with NIC."""
    gold, pred = [], []
    for r, spans in zip(records, found):
        if column == "nic_phone":
            other = [(s, e) for s, e, k in gold_all(r) if k == "ID_NUMBER"]
            gold.append({g for g in one_id_type([g for g in gold_all(r) if g[2] in ("NIC", "PHONE")])})
            pred.append({p for p in _tuples(spans) if p[2] in ("ID_NUMBER", "PHONE") and not (p[2] == "ID_NUMBER" and any(p[0] < e and s < p[1] for s, e in other))})
        else:
            gold.append(set(one_id_type(gold_all(r))))
            pred.append(_tuples(spans))
    return gold, pred


def _tuples(spans: list[dict]) -> set[Span]:
    return {(s["start"], s["end"], s["label"]) for s in renamed(spans)}


def rows_of(column: str, records: list[dict]) -> list[int]:
    """The prompts of a column."""
    return [i for i, r in enumerate(records) if column != "mixed_script" or "-" in r["ext"]["variety"]]


def counts(gold: list[set[Span]], pred: list[set[Span]], groups: list[str]) -> np.ndarray:
    """(tp, answers, gold values) per group of prompts, in the order in which the groups appear."""
    index: dict[str, int] = {}
    out = np.zeros((len(set(groups)), 3), dtype=np.int64)
    for g, p, name in zip(gold, pred, groups):
        out[index.setdefault(name, len(index))] += (len(g & p), len(p), len(g))
    return out


def f1(c: np.ndarray) -> np.ndarray:
    return 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)


def resample(tables: dict[str, np.ndarray], rounds: int = ROUNDS, seed: int = 42) -> dict[str, np.ndarray]:
    """{system: F1 of every round}. All systems get the same groups in a round, so their differences are paired."""
    n, rng = len(next(iter(tables.values()))), np.random.default_rng(seed)
    out = {k: np.empty(rounds) for k in tables}
    for i in range(rounds):
        times = np.bincount(rng.integers(0, n, n), minlength=n)
        for k, c in tables.items():
            out[k][i] = f1(times @ c)
    return out


def p_value(difference: np.ndarray) -> float:
    """Two-sided: how often does the difference change its sign? Never 0: that would claim more than the number of rounds can show."""
    n = len(difference)
    return min(1.0, 2 * (min((difference <= 0).sum(), (difference >= 0).sum()) + 1) / (n + 1))


def holm(p: list[float]) -> list[float]:
    order, out, top = sorted(range(len(p)), key=p.__getitem__), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, p[i] * (len(p) - rank)))
        out[i] = top
    return out


def choose(records: list[dict], make, better=max) -> tuple[float, dict[str, float]]:
    """The limit of GRID with the best F1 on validate; of equal ones the lowest. `make(limit)` -> answers per prompt."""
    scores = {}
    for limit in GRID:
        c = counts(*sets("test", records, make(limit)), [r["id"] for r in records]).sum(0)
        scores[limit] = float(f1(c))
    best = better(GRID, key=lambda g: (scores[g], -g))
    return best, {str(k): round(v, 4) for k, v in scores.items()}


def limits() -> tuple[dict[str, float], dict]:
    """The tools' limits from the saved comparison; the two that are new here from validate."""
    out = dict(json.loads((data_root() / "results" / "test" / "baselines.json").read_text(encoding="utf-8"))["limits"])
    records, tried = load("validate"), {}
    b, g = model_answers(STAGE_B, "validate"), {i: x["spans"] for i, x in saved_answers("gliner", "validate").items()}
    ours = [as_spans(merge(r["text"], regex_candidates(r["text"]), b[r["id"]])) for r in records]
    out["all_three"], tried["all_three"] = choose(records, lambda x: [add(o, above(g[r["id"]], x)) for r, o in zip(records, ours)])
    if a := model_answers(STAGE_A, "validate"):
        out["stage_a"], tried["stage_a"] = choose(records, lambda x: [above(a[r["id"]], x) for r in records])
    return out, tried


def check_final(result: dict) -> None:
    """The hybrid, the regex layer and XLM-R must have the counts of the final test score: otherwise this is another system."""
    final = json.loads((data_root() / "results" / "test" / "final.json").read_text(encoding="utf-8"))
    old = json.loads((data_root() / "results" / "test" / "baselines.json").read_text(encoding="utf-8"))
    for split in ("test", "test_mixed"):
        for name, theirs in {"hybrid": "merged", "regex": "regex", "xlmr": "xlmr", "presidio": "presidio", "spacy": "spacy", "gliner": "gliner"}.items():
            want = old[split]["systems"][theirs]["micro"]
            got = result["columns"][split]["systems"][name]
            if {k: got[k] for k in ("tp", "fp", "fn")} != {k: want[k] for k in ("tp", "fp", "fn")}:
                raise SystemExit(f"{split} {name}: not the saved test score: {got} instead of {want}")
        if final[split]["merged"]["micro"]["tp"] != result["columns"][split]["systems"]["hybrid"]["tp"]:
            raise SystemExit(f"{split}: not the final test score")


def report(rounds: int = ROUNDS) -> dict:
    chosen, tried = limits()
    result: dict = {"date": utc_now(), "git_commit": git_commit(), "limits": chosen, "limits_tried_on_validate": tried, "rounds": rounds,
                    "names": NAMES, "columns": {}, "tests": []}
    answers = {split: (load(split), systems(split, chosen)) for split in dict.fromkeys(COLUMNS.values())}
    for column, split in COLUMNS.items():
        records, found = answers[split]
        rows = rows_of(column, records)
        records, found = [records[i] for i in rows], {k: [v[i] for i in rows] for k, v in found.items()}
        groups, tables, out = [r.get("group") or r["id"] for r in records], {}, {}
        for name, spans in found.items():
            gold, pred = sets(column, records, spans)
            tables[name] = counts(gold, pred, groups)
            tp, np_, ng = map(int, tables[name].sum(0))
            clean = [bool(p) for g, p, r in zip(gold, pred, records) if not r["spans"]]
            out[name] = {**prf(tp, np_ - tp, ng - tp), "clean_flagged": sum(clean), "clean": len(clean)}
        drawn = resample(tables, rounds)
        for name in out:
            out[name]["f1_95"] = [round(float(q), 4) for q in np.quantile(drawn[name], (.025, .975))]
        for a, b in [("hybrid", k) for k in out if k != "hybrid"] + ([("xlmr", "stage_a")] if "stage_a" in out else []):
            if a in out:
                d = drawn[a] - drawn[b]
                result["tests"].append({"column": column, "a": a, "b": b, "difference": round(out[a]["f1"] - out[b]["f1"], 4),
                                        "d_95": [round(float(q), 4) for q in np.quantile(d, (.025, .975))], "p": p_value(d)})
        result["columns"][column] = {"split": split, "prompts": len(records), "groups": len(set(groups)), "values": int(ng), "systems": out}
    for t, p in zip(result["tests"], holm([t["p"] for t in result["tests"]])):
        t["p_holm"] = round(p, 5)
    result["missing"] = sorted({n for c in result["columns"].values() for n in NAMES if n not in c["systems"]})
    check_final(result)
    return result


def show(result: dict) -> None:
    columns = result["columns"]
    print("score limits:", result["limits"])
    print(f"{'':32}" + "".join(f"{c:>22}" for c in columns))
    print(f"{'prompts':32}" + "".join(f"{c['prompts']:>22}" for c in columns.values()))
    for k, name in NAMES.items():
        cells = [c["systems"].get(k) for c in columns.values()]
        print(f"{name:32}" + "".join(f"{'{:.3f} ({:.3f}-{:.3f})'.format(x['f1'], *x['f1_95']) if x else '-':>22}" for x in cells))
    print("\ndifference in F1, 95% interval, p after Holm")
    for t in result["tests"]:
        print(f"{t['column']:14}{t['a']:>8} - {t['b']:10}{t['difference']:+.3f}  ({t['d_95'][0]:+.3f} to {t['d_95'][1]:+.3f})  p {t['p_holm']:.4f}{'' if t['p_holm'] < .05 else '  not significant'}")
    if result["missing"]:
        print("\nNOT COMPLETE, no answers for:", ", ".join(NAMES[n] for n in result["missing"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict")
    a.add_argument("model", choices=(STAGE_A, STAGE_B))
    a.add_argument("split", choices=[s for s in FILES if s != "train"])
    a.add_argument("--part", default="1/1", metavar="I/N")
    b = sub.add_parser("report")
    b.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "predict":
        from .final_test import predict
        require_frozen(args.split)
        predict(args.split, args.part, model=args.model)
        return 0
    result = report()
    show(result)
    out = args.out or data_root() / "results" / "test" / "ablation.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
