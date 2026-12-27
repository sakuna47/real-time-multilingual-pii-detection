"""Run a trained XLM-R detector and score it.

    python -m src.ner.predict <model dir> --text "මගේ නම කමල් පෙරේරා"
    python -m src.ner.predict <model dir> --file data/splits/sri_lankan/dev.jsonl --out data/results/ner/validate.json

Scores use exact start, end and type, the same rule as src/detect/evaluate.py, so the layers can be compared.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..detect.evaluate import prf
from ..pii_data.record import XLMR_LABELS, iter_jsonl
from .data import MAX_LEN, STRIDE, decode, encode, gold_spans, merge_windows


class Tagger:
    """text -> [{start, end, label, score}]"""

    def __init__(self, model, tokenizer, device=None, max_len: int = MAX_LEN, stride: int = STRIDE):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer, self.max_len, self.stride = tokenizer, max_len, stride

    @classmethod
    def load(cls, path: str | Path, device=None) -> "Tagger":
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        meta = Path(path) / "training.json"
        cfg = json.loads(meta.read_text(encoding="utf-8"))["config"] if meta.exists() else {}
        return cls(AutoModelForTokenClassification.from_pretrained(path), AutoTokenizer.from_pretrained(path), device,
                   cfg.get("max_len", MAX_LEN), cfg.get("stride", STRIDE))

    def __call__(self, text: str) -> list[dict]:
        return self.batch([text])[0]

    def batch(self, texts: list[str], batch_size: int = 32) -> list[list[dict]]:
        torch = self.torch
        wins = encode(self.tokenizer, texts, self.max_len, self.stride) if texts else []
        order = sorted(range(len(wins)), key=lambda i: len(wins[i]["input_ids"]))     # similar lengths together
        per_text: list[list] = [[] for _ in texts]
        self.model.eval()
        amp = torch.autocast("cuda", dtype=amp_dtype(torch)) if str(self.device).startswith("cuda") else _nothing()
        with torch.inference_mode(), amp:
            for i in range(0, len(order), batch_size):
                part = [wins[j] for j in order[i:i + batch_size]]
                ids, mask = pad([w["input_ids"] for w in part], self.tokenizer.pad_token_id, torch)
                logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
                p, y = logits.float().softmax(-1).max(-1)
                for w, yy, pp in zip(part, y.tolist(), p.tolist()):
                    n = len(w["input_ids"])
                    per_text[w["rec"]].append((w["offsets"], list(zip(yy[:n], pp[:n]))))
        return [decode(t, merge_windows(w)) for t, w in zip(texts, per_text)]


def amp_dtype(torch):
    """bf16 where the GPU supports it in hardware (A100, L4); the free T4 uses fp16."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _nothing():
    from contextlib import nullcontext
    return nullcontext()


def pad(rows: list[list[int]], value: int, torch):
    """Right-padded tensor and its attention mask."""
    n = max(map(len, rows))
    ids = torch.tensor([r + [value] * (n - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
    return ids, mask


def score(records: list[dict], predictions: list[list[dict]], gold_of=gold_spans, labels=XLMR_LABELS) -> dict:
    """Entity-level report over the 12 XLM-R types, or over other `labels` with their own `gold_of(record)`."""
    tp, fp, fn, part = Counter(), Counter(), Counter(), Counter()
    by_var: dict[str, Counter] = defaultdict(Counter)
    kind, kind_hit = Counter(), Counter()
    mix: dict[str, Counter] = defaultdict(Counter)
    for r, spans in zip(records, predictions):
        gold = set(gold_of(r))
        pred = {(s["start"], s["end"], s["label"]) for s in spans}
        var = (r.get("ext") or {}).get("variety") or r["language"]["primary"]
        by_var[var].update(tp=len(pred & gold), fp=len(pred - gold), fn=len(gold - pred))
        tp.update(k for *_, k in pred & gold)
        fp.update(k for *_, k in pred - gold)
        for s, e, k in gold - pred:
            fn[k] += 1
            part[k] += any(k == k2 and s < e2 and s2 < e for s2, e2, k2 in pred)
        if "hard_negative" in (r.get("tags") or []):
            k = r["ext"].get("distractor_kind", "?")
            kind[k] += 1
            # only a detection on the look-alike number counts here; names in the sentence are scored above
            kind_hit[k] += any(d["start"] < e and s < d["end"] for d in r["distractors"] for s, e, _ in pred)
        elif name := (r.get("ext") or {}).get("mix"):       # src/sl_gen/mixed.py: PII and look-alikes together
            hits = [any(d["start"] < e and s < d["end"] for s, e, _ in pred) for d in r["distractors"]]
            mix[name].update(records=1, tp=len(pred & gold), fp=len(pred - gold), fn=len(gold - pred),
                             lookalikes=len(hits), flagged=sum(hits))
            if hits:
                mix[f"kind:{r['ext']['distractor_kind']}"].update(lookalikes=len(hits), flagged=sum(hits))
    by_type = {k: {**prf(tp[k], fp[k], fn[k]),
                   "overlap_recall": round((tp[k] + part[k]) / (tp[k] + fn[k]), 4) if tp[k] + fn[k] else 0.0}
               for k in labels if tp[k] + fp[k] + fn[k]}
    with_gold = [k for k in by_type if tp[k] + fn[k]]
    n = sum(kind.values())
    looks, flagged = (sum(c[x] for m, c in mix.items() if not m.startswith("kind:")) for x in ("lookalikes", "flagged"))
    mixed = {"mixed": {
        "lookalikes": looks, "flagged": flagged, "false_positive_rate": round(flagged / looks, 4) if looks else None,
        "by_kind": {m[5:]: f"{c['flagged']}/{c['lookalikes']}" for m, c in sorted(mix.items()) if m.startswith("kind:")},
        "by_mix": {m: {"records": c["records"], "lookalikes_flagged": f"{c['flagged']}/{c['lookalikes']}",
                       **prf(c["tp"], c["fp"], c["fn"])} for m, c in sorted(mix.items()) if not m.startswith("kind:")}}}
    return {"records": len(records), "micro": prf(sum(tp.values()), sum(fp.values()), sum(fn.values())),
            "macro_f1": round(sum(by_type[k]["f1"] for k in with_gold) / len(with_gold), 4) if with_gold else None,
            "by_type": by_type,
            "by_variety": {v: prf(c["tp"], c["fp"], c["fn"]) for v, c in sorted(by_var.items())},
            "hard_negatives": {"records": n, "with_detection": sum(kind_hit.values()),
                               "false_positive_rate": round(sum(kind_hit.values()) / n, 4) if n else None,
                               "by_kind": {k: f"{kind_hit[k]}/{v}" for k, v in sorted(kind.items())}},
            **(mixed if mix else {})}


def latency(tagger: Tagger, texts: list[str]) -> dict:
    """Milliseconds for one prompt at a time, as in real use (first 3 calls are warm-up)."""
    ms = []
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        tagger(t)
        if i >= 3:
            ms.append((time.perf_counter() - t0) * 1000)
    ms.sort()
    return {"device": str(tagger.device), "n": len(ms), "median": round(ms[len(ms) // 2], 1),
            "p95": round(ms[int(len(ms) * .95)], 1)} if ms else {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--text")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device")
    ap.add_argument("--latency", type=int, default=100, help="time N single prompts (0 = skip)")
    args = ap.parse_args(argv)
    tagger = Tagger.load(args.model, args.device)
    if args.text:
        for s in tagger(args.text):
            print(s["label"], repr(args.text[s["start"]:s["end"]]), s["score"])
    if args.file:
        records = list(iter_jsonl(args.file))
        report = {"model": args.model.as_posix(), "file": args.file.as_posix(),
                  **score(records, tagger.batch([r["text"] for r in records]))}
        if args.latency:
            report["latency_ms"] = latency(tagger, [r["text"] for r in records[:args.latency + 3]])
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
