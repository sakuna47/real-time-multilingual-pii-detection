"""The one final test score. Nothing is tuned here: the model, its score limits and the merger are the ones chosen on validate.

    python -m src.validate.refresh_test --freeze                # 1. lock the test files
    python -m src.detect.final_test predict test --part 1/2     # 2. XLM-R's answers, 2/2 beside it; then test_mixed
    python -m src.detect.final_test report                      # 3. scores -> data/results/test/final.json, written once

    python -m src.detect.final_test english                     # the English test prompts -> final_english.json, written once

`report` never replaces final.json: a second call shows the saved result. The ready-made tools are scored by src.detect.baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import git_commit, utc_now
from ..pii_data.record import iter_jsonl
from ..validate.refresh_test import require_frozen
from .evaluate_merge import FILES, answers, gold_all, report
from .merge import LIMITS, MERGE_VERSION
from .regex_engine import ENGINE_VERSION

MODEL, SPLITS = "xlmr_b3", ("test", "test_mixed")
ENGLISH = "test_english"          # English prompts with Sri Lankan details (src/sl_gen/english_lk.py), made after the first test score


def saved(split: str, model: str = MODEL) -> dict[str, list[dict]]:
    folder = data_root() / "results" / "ner" / "predictions"
    return {r["id"]: r["spans"] for p in sorted(folder.glob(f"{model}_{split}.part*.jsonl")) for r in iter_jsonl(p)}


def predict(split: str, part: str, size: int = 24, model: str = MODEL) -> None:
    """Append XLM-R's answers for this part; prompts already answered are skipped, so an interrupted run continues."""
    from ..ner.predict import Tagger
    i, n = map(int, part.split("/"))
    done = saved(split, model).keys()
    todo = [r for r in list(iter_jsonl(data_root() / "splits" / FILES[split]))[i - 1::n] if r["id"] not in done]
    todo.sort(key=lambda r: len(r["text"]))
    tagger, start = Tagger.load(data_root() / "models" / model), time.perf_counter()
    path = data_root() / "results" / "ner" / "predictions" / f"{model}_{split}.part{i}of{n}.jsonl"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for k in range(0, len(todo), size):
            rows = todo[k:k + size]
            for r, spans in zip(rows, tagger.batch([r["text"] for r in rows], 8)):
                f.write(json.dumps({"id": r["id"], "spans": spans}, ensure_ascii=False) + "\n")
            f.flush()
            if k // size % 10 == 0:
                print(f"{split} {part}: {k + len(rows)}/{len(todo)}, {time.perf_counter() - start:.0f} s", flush=True)
    print(f"{split} {part}: done", flush=True)


def join(split: str) -> None:
    """All parts in one file, in the order of the split: src.detect.baselines compare reads this one."""
    rows, order = saved(split), [r["id"] for r in iter_jsonl(data_root() / "splits" / FILES[split])]
    path = data_root() / "results" / "ner" / "predictions" / f"{MODEL}_{split}.jsonl"
    path.write_text("".join(json.dumps({"id": i, "spans": rows[i]}, ensure_ascii=False) + "\n" for i in order), encoding="utf-8", newline="\n")


def interval(records: list[dict], spans: list[list[dict]], rounds: int = 1000) -> list[float]:
    """95% interval of the F1, by drawing whole groups (prompts made from the same source) again and again."""
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r, found in zip(records, spans):
        gold, pred = set(gold_all(r)), {(s["start"], s["end"], s["label"]) for s in found}
        for k, v in enumerate((len(gold & pred), len(pred), len(gold))):
            groups[r.get("group") or r["id"]][k] += v
    rows, rng, scores = list(groups.values()), random.Random(42), []
    for _ in range(rounds):
        tp, np, ng = map(sum, zip(*rng.choices(rows, k=len(rows))))
        scores.append(2 * tp / (np + ng) if np + ng else 0.0)
    scores.sort()
    return [round(scores[int(rounds * q)], 4) for q in (.025, .975)]


def scores(records: list[dict], predictions: dict[str, list[dict]]) -> dict:
    if missing := sum(r["id"] not in predictions for r in records):
        raise SystemExit(f"{missing} prompts have no answer yet")
    return {k: {**report(records, v), "f1_95": interval(records, v)} for k, v in answers(records, predictions).items()}


def final() -> dict:
    out = data_root() / "results" / "test" / "final.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    weights = data_root() / "models" / MODEL / "model.safetensors"
    result = {"date": utc_now(), "git_commit": git_commit(), "model": MODEL, "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "engine_version": ENGINE_VERSION, "merge_version": MERGE_VERSION, "limits": vars(LIMITS),
              "freeze": json.loads((data_root() / "splits" / "test_freeze.json").read_text(encoding="utf-8"))}
    for split in SPLITS:
        records, predictions = list(iter_jsonl(data_root() / "splits" / FILES[split])), saved(split)
        result[split] = scores(records, predictions)
        join(split)
        if split == "test":
            result["test_human_checked"] = scores([r for r in records if r["validation"]["status"] == "human_verified"], predictions)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def final_english() -> dict:
    """One score on the English test prompts, with the detector as the app runs it. Written once, apart from final.json."""
    out = data_root() / "results" / "test" / "final_english.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    records, predictions = list(iter_jsonl(data_root() / "splits" / FILES[ENGLISH])), saved(ENGLISH)
    weights = data_root() / "models" / MODEL / "model.safetensors"
    result = {"date": utc_now(), "git_commit": git_commit(), "model": MODEL, "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "engine_version": ENGINE_VERSION, "merge_version": MERGE_VERSION, "limits": vars(LIMITS), ENGLISH: scores(records, predictions)}
    for kind in sorted({r["ext"]["mix"] for r in records}):
        result[f"{ENGLISH}_{kind}"] = scores([r for r in records if r["ext"]["mix"] == kind], predictions)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def show(result: dict) -> None:
    for split in (k for k in result if k.startswith("test")):
        print(f"\n{split}: {result[split]['merged']['records']} prompts\n{'':8}{'P':>7}{'R':>7}{'F1':>7}{'95% interval':>16}{'macro':>7}{'missed':>8}{'clean flagged':>15}")
        for k, r in result[split].items():
            m, p = r["micro"], r["prompts"]
            print(f"{k:8}{m['precision']:7.3f}{m['recall']:7.3f}{m['f1']:7.3f}{'{:.3f} to {:.3f}'.format(*r['f1_95']):>16}{r['macro_f1'] or 0:7.3f}"
                  f"{r['values_missed_completely']['n']:8}{str(p['fp']) + '/' + str(p['fp'] + p['tn']):>15}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict")
    a.add_argument("split", choices=(*SPLITS, ENGLISH))
    a.add_argument("--part", default="1/1", metavar="I/N")
    sub.add_parser("report")
    sub.add_parser("english")
    args = ap.parse_args(argv)
    require_frozen(ENGLISH if args.cmd == "english" or getattr(args, "split", "") == ENGLISH else "test")
    if args.cmd == "predict":
        predict(args.split, args.part)
    elif args.cmd == "english":
        show(final_english())
    else:
        show(final())
    return 0


if __name__ == "__main__":
    sys.exit(main())
