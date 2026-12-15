"""Placeholder-translation engine: source records -> Sri Lankan Sinhala/Tamil v1 records.

    python -m src.translate.pipeline --source nemotron --limit 50
    python -m src.translate.pipeline --source wildchat --limit 20 --langs si,ta
    python -m src.translate.pipeline --source aya --limit 10
    python -m src.translate.pipeline --source nemotron --limit 20 --dry-run      # offline, fake model
    python -m src.translate.pipeline --source nemotron --new 2500                # N more, skipping done/rejected
    python -m src.translate.pipeline --source nemotron --new 2000 --labels BANK_ACCOUNT,CREDIT_CARD,VEHICLE_NUMBER
        --models translator=deepseek:deepseek-flash,codemixer=deepseek:deepseek-flash,inserter=deepseek:deepseek-flash

Flow per record:
  spans (Nemotron)          mask -> translate -> [code-mix] -> fill
  no spans (WildChat, en)   insert placeholders -> translate -> [code-mix] -> fill
  native (Aya, WildChat si/ta)  insert placeholders -> [code-mix] -> fill
Each source record becomes ONE variety, chosen by a hash of its id (--mix sets the shares).
Records are processed and written in chunks (--chunk, default 300): a crash loses at most one
chunk, a progress line is printed per chunk, and the budget is re-checked between chunks.

Output: <data_root>/generated/sri_lankan/<source>/<variety>.jsonl, rejected.jsonl (stage + reason),
manifest.json. Re-running continues: records already written are skipped, and LLM answers
come from the cache.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import json
import sys
import time
from collections import Counter
from pathlib import Path

from ..common.excluded import excluded_sources
from ..common.paths import data_root, sources_dir
from ..common.runinfo import run_id as make_run_id
from ..llm import get_llm
from ..llm.config import load_config
from ..llm.mock import MockClient
from ..pii_data.manifest import write_manifest
from ..sl_gen import varieties
from ..sl_gen.personas import PersonaFactory, pool_for
from . import steps
from .fill import build_record, fill
from .mask import mask

PIPELINE_VERSION = "1.0"
SOURCES = {
    "nemotron": [("nemotron_pii", "train.jsonl"), ("nemotron_pii", "test.jsonl")],
    "wildchat": [("wildchat", "prompts.jsonl"), ("wildchat", "native.jsonl")],
    "aya": [("aya", "si.jsonl"), ("aya", "ta.jsonl")],
    "ai4privacy": [("ai4privacy", "en.jsonl")],   # passport / licence rows only; see src/sources/ai4privacy.py
}
DEFAULT_MIX = {"native": 0.4, "en": 0.3, "rom": 0.3}


def _h(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def parse_mix(s: str) -> dict[str, float]:
    mix = {k: float(v) for k, v in (p.split(":") for p in s.split(","))}
    if set(mix) - {"native", "en", "rom"}:
        raise SystemExit("--mix keys are native, en, rom")
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


def assign_variety(rec: dict, langs: list[str], mix: dict[str, float], seed: int) -> varieties.Variety:
    src_lang = rec["language"]["primary"]
    h = _h(seed, rec["id"])
    lang = src_lang if src_lang in ("si", "ta") else langs[h % len(langs)]
    r, acc, kind = (h >> 20) % 10_000 / 10_000, 0.0, "native"
    for k in ("native", "en", "rom"):
        acc += mix.get(k, 0)
        if r < acc:
            kind = k
            break
    return varieties.get(lang if kind == "native" else f"{lang}-{kind}")


def output_id(rec: dict, v: varieties.Variety) -> str:
    prefix, local = rec["id"].split(":", 1)[0], rec["id"].rsplit(":", 1)[-1]
    return f"{prefix}-tr:{v.lang}:{local}-{v.code}"


def load_source(name: str, *, limit: int | None, seed: int, all_aya: bool = False,
                max_chars: int = 1200, labels: set[str] | None = None, match: str | None = None) -> list[dict]:
    """`labels`: keep only records with at least one span of these labels (e.g. the v2 types).
    `match`: keep only records whose text matches this regex (case-insensitive), e.g. passport prompts."""
    pattern = re.compile(match, re.I) if match else None
    rows = []
    for folder, fname in SOURCES[name]:
        path = sources_dir(folder) / fname
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if len(r["text"]) > max_chars or r["id"] in excluded_sources():
                continue
            if name in ("nemotron", "ai4privacy") and ("has_unmapped_pii" in r["tags"] or not r["spans"]):
                continue
            if name == "aya" and not all_aya and "personal_intent" not in r["tags"]:
                continue
            if labels and not any(s["label"] in labels or f"{s['label']}:{s.get('subtype')}" in labels
                                  for s in r["spans"]):
                continue
            if pattern and not pattern.search(r["text"]):
                continue
            rows.append(r)
    if not rows:
        raise SystemExit(f"no usable records for {name}; run: python -m src.sources.run {name}")
    rows.sort(key=lambda r: _h(seed, "order", r["id"]))
    return rows[:limit] if limit else rows


class Out:
    def __init__(self, source: str):
        self.dir = data_root() / "generated" / "sri_lankan" / source
        self.dir.mkdir(parents=True, exist_ok=True)
        self.existing = set()
        for p in self.dir.glob("*.jsonl"):
            if p.name != "rejected.jsonl":
                self.existing.update(json.loads(l)["id"] for l in open(p, encoding="utf-8") if l.strip())
        self.files: dict[str, object] = {}
        self.rejected = open(self.dir / "rejected.jsonl", "a", encoding="utf-8", newline="\n")
        self.stats: Counter[str] = Counter()

    def content_rejections(self) -> set[str]:
        """Source ids rejected before for a content reason (not suitable, failed checks...).
        Rejections caused by API errors are not included, so those records are retried."""
        ids = set()
        path = self.dir / "rejected.jsonl"
        if path.exists():
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                if "Error" not in r.get("reason", ""):
                    ids.add(r["source_id"])
        return ids

    def write(self, rec: dict) -> None:
        v = rec["ext"]["variety"]
        if v not in self.files:
            self.files[v] = open(self.dir / f"{v}.jsonl", "a", encoding="utf-8", newline="\n")
        self.files[v].write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.stats[f"written:{v}"] += 1

    def reject(self, rec: dict, v, stage: str, reason: str, run: str) -> None:
        self.rejected.write(json.dumps({"run_id": run, "source_id": rec["id"], "variety": v.code,
                                        "stage": stage, "reason": reason}, ensure_ascii=False) + "\n")
        self.stats[f"rejected:{stage}"] += 1

    def flush(self) -> None:
        for f in self.files.values():
            f.flush()
        self.rejected.flush()

    def close(self) -> None:
        for f in self.files.values():
            f.close()
        self.rejected.close()


def run(source: str, *, limit: int | None, langs: list[str], mix: dict[str, float], seed: int,
        batch_size: int, workers: int, dry_run: bool, all_aya: bool = False,
        min_budget_usd: float | None = 1.0, new: int | None = None, chunk: int = 300,
        labels: set[str] | None = None, models: dict[str, str] | None = None,
        name_pools: bool = True, match: str | None = None) -> Counter:
    roles = ("inserter", "translator", "codemixer")
    cfg = load_config(overrides=models or None)
    providers = {cfg.role(r).model.split(":", 1)[0] for r in roles}
    print("models: " + ", ".join(f"{r}={cfg.role(r).model}" for r in roles), flush=True)
    if not dry_run and min_budget_usd is not None:
        remaining = _remaining(providers)
        if remaining is not None and remaining < min_budget_usd:
            raise SystemExit(f"stopping: estimated remaining credit ${remaining} ({'/'.join(sorted(providers))}) "
                             f"is below ${min_budget_usd} (python -m src.llm.cost; change --min-budget to override)")
        print(f"estimated remaining credit ({'/'.join(sorted(providers))}): ${remaining}", flush=True)
    run = make_run_id(f"tr-{source}")
    client = MockClient(handler=steps.dry_run_handler) if dry_run else None
    llms = {role: get_llm(role, config=cfg, dry_run=dry_run, run_id=run, provider_client=client)
            for role in roles}
    # name pools: dev/test records only use held-out names/places, train records only the rest
    factory = ({p: PersonaFactory(seed=seed, pool=p) for p in ("train", "heldout")} if name_pools
               else PersonaFactory(seed=seed))
    probe = factory["train"] if name_pools else factory
    if len(probe.surnames) < 50:
        print(f"warning: only {len(probe.surnames)} surnames have all three spellings; run "
              "`python -m src.sl_gen.run fill-scripts` and review resources/sl before a real run", flush=True)
    out = Out(source)

    todo = []
    # --new N: walk the whole source in stable hash order and take the first N records that were
    # neither written nor rejected for a content reason before (API errors are retried).
    skip_rejected = out.content_rejections() if new else set()
    for rec in load_source(source, limit=None if new else limit, seed=seed, all_aya=all_aya, labels=labels,
                           match=match):
        v = assign_variety(rec, langs, mix, seed)
        if output_id(rec, v) in out.existing:
            out.stats["skipped:already_done"] += 1
            continue
        if rec["id"] in skip_rejected:
            out.stats["skipped:rejected_before"] += 1
            continue
        todo.append({"rec": rec, "v": v, "models": [], "tags": []})
        if new and len(todo) >= new:
            break
    print(f"{source}: {len(todo)} records to process ({out.stats['skipped:already_done']} already done)", flush=True)

    # Process and write in chunks: each finished chunk is on disk (Drive) before the next starts,
    # so a crash loses at most one chunk, progress is visible, and the budget is re-checked.
    size = chunk if chunk and chunk > 0 else max(len(todo), 1)
    started = time.monotonic()
    for i in range(0, len(todo), size):
        part = todo[i:i + size]
        _process(part, llms=llms, langs=langs, batch_size=batch_size, workers=workers, seed=seed,
                 factory=factory, out=out, run=run)
        out.flush()
        done = min(i + size, len(todo))
        written = sum(v for k, v in out.stats.items() if k.startswith("written:"))
        rejected = sum(v for k, v in out.stats.items() if k.startswith("rejected:"))
        cost = _run_cost(run) if not dry_run else 0.0
        mins = (time.monotonic() - started) / 60
        print(f"[{done}/{len(todo)}] written {written}, rejected {rejected}, "
              f"this run ${cost:.2f}, {mins:.1f} min", flush=True)
        if not dry_run and min_budget_usd is not None and done < len(todo):
            left = _remaining(providers)
            if left is not None and left < min_budget_usd:
                print(f"stopping early: estimated remaining credit ${left} is below ${min_budget_usd}. "
                      "Re-run later with the same command to continue.", flush=True)
                break
    out.close()
    write_manifest(out.dir, dataset=f"sri_lankan/{source}",
                   config={"langs": langs, "mix": mix, "seed": seed, "pipeline_version": PIPELINE_VERSION,
                           "dry_run": dry_run, "labels": sorted(labels or []), "match": match,
                           "models": {r: cfg.role(r).model for r in roles}})
    return out.stats


def _remaining(providers: set[str]) -> float | None:
    from ..common.paths import logs_dir
    from ..llm.cost import remaining_for
    return remaining_for(logs_dir() / "llm_calls.jsonl", providers)


def _run_cost(run_id: str) -> float:
    from ..common.paths import logs_dir
    from ..llm.cost import report
    log = logs_dir() / "llm_calls.jsonl"
    return report(log, run=run_id).get("total_usd", 0.0) if log.exists() else 0.0


def _process(todo: list[dict], *, llms: dict, langs: list[str], batch_size: int, workers: int, seed: int,
             factory: "PersonaFactory | dict[str, PersonaFactory]", out: "Out", run: str) -> None:
    """Steps 1-4 for one chunk of records; results are written through `out`."""
    # 1. mask (spans) or insert placeholders (no spans)
    to_insert = [t for t in todo if not t["rec"]["spans"]]
    for t in todo:
        if t["rec"]["spans"]:
            m = mask(t["rec"])
            t["text"], t["slots"] = m.text, {k: s.to_dict() for k, s in m.slots.items()}
    for lang in sorted({t["rec"]["language"]["primary"] for t in to_insert}):
        group = [t for t in to_insert if t["rec"]["language"]["primary"] == lang]
        res = steps.insert(llms["inserter"], [t["rec"]["text"] for t in group], lang, batch_size, workers)
        for t, (val, err) in zip(group, res):
            if err:
                t["fail"] = ("insert", err)
            elif not val["suitable"]:
                t["fail"] = ("insert", "not suitable for personal details")
            else:
                t["text"], t["slots"] = val["text"], val["slots"]
                t["models"].append(llms["inserter"].model_record("insert_v1"))
                t["tags"].append("placeholder_inserted")

    # 2. translate English -> si / ta
    for lang in langs:
        group = [t for t in todo if "fail" not in t and t["rec"]["language"]["primary"] == "en" and t["v"].lang == lang]
        if not group:
            continue
        res = steps.translate(llms["translator"], [t["text"] for t in group], lang, batch_size, workers)
        for t, (val, err) in zip(group, res):
            if err:
                t["fail"] = ("translate", err)
            else:
                t["text"] = val
                t["models"].append(llms["translator"].model_record(steps.TRANSLATE_PROMPT))

    # 3. code-mix / romanise
    for code in ("si-en", "ta-en", "si-rom", "ta-rom"):
        group = [t for t in todo if "fail" not in t and t["v"].code == code]
        if not group:
            continue
        res = steps.codemix(llms["codemixer"], [t["text"] for t in group], varieties.get(code),
                            batch_size, workers, seed=seed)
        for t, (val, err) in zip(group, res):
            if err:
                t["fail"] = ("codemix", err)
            else:
                t["text"] = val
                t["models"].append(llms["codemixer"].model_record("codemix_v1"))

    # 4. fill and write
    for t in todo:
        rec, v = t["rec"], t["v"]
        if "fail" in t:
            out.reject(rec, v, *t["fail"], run)
            continue
        fac = factory[pool_for(rec["id"])] if isinstance(factory, dict) else factory   # group = source id
        filled, err = fill(t["text"], t["slots"], v, fac, seed_key=f"{seed}:{rec['id']}",
                           context=(rec.get("text") or "",))
        if err:
            out.reject(rec, v, "fill", err, run)
            continue
        native_src = rec["language"]["primary"] in ("si", "ta")
        method = "llm_generated" if native_src else "translated_placeholder"
        made = build_record(filled=filled, source=rec, variety=v, method=method, masked_target=t["text"],
                            models=t["models"], extra_tags=t["tags"], seed=seed,
                            pipeline_version=PIPELINE_VERSION)
        if made["validation"]["status"] == "auto_failed":
            out.reject(rec, v, "validate", "; ".join(made["validation"]["checks"]["errors"]), run)
            continue
        out.write(made)


def _label_list(s: str | None) -> set[str] | None:
    if not s:
        return None
    from ..pii_data.record import LABEL_SETS, LATEST_LABEL_SET
    labels = {x.strip() for x in s.split(",") if x.strip()}
    bad = {x for x in labels if x.split(":", 1)[0] not in LABEL_SETS[LATEST_LABEL_SET]}
    if bad:
        raise SystemExit(f"--labels: unknown {sorted(bad)}")
    return labels


def _models(s: str | None) -> dict[str, str] | None:
    if not s:
        return None
    out = {}
    for part in s.split(","):
        role, _, spec = part.partition("=")
        if not spec or ":" not in spec:
            raise SystemExit(f"--models: expected role=provider:model, got {part!r}")
        out[role.strip()] = spec.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--limit", type=int, default=None, help="first N source records (stable order)")
    ap.add_argument("--new", type=int, default=None,
                    help="process N records not yet written or rejected before (use this for later stages)")
    ap.add_argument("--langs", default="si,ta")
    ap.add_argument("--mix", default="native:0.4,en:0.3,rom:0.3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--all-aya", action="store_true", help="Aya: use all prompts, not only personal-intent ones")
    ap.add_argument("--dry-run", action="store_true", help="offline fake model (tests the pipeline only)")
    ap.add_argument("--chunk", type=int, default=300,
                    help="process and write this many records at a time (0 = all at once, the old behaviour)")
    ap.add_argument("--labels", default=None,
                    help="only source records with a span of one of these labels, e.g. BANK_ACCOUNT,CREDIT_CARD; "
                         "LABEL:SUBTYPE picks one subtype, e.g. ID_NUMBER:OTHER (tax ids)")
    ap.add_argument("--match", default=None,
                    help="only source records whose text matches this regex, e.g. 'passport|driving licen'")
    ap.add_argument("--models", default=None,
                    help="role=provider:model overrides, e.g. translator=deepseek:deepseek-flash,codemixer=...")
    ap.add_argument("--no-name-pools", action="store_true",
                    help="use all names for every record (old behaviour; default keeps test names out of training)")
    ap.add_argument("--min-budget", type=float, default=1.0,
                    help="refuse to start if estimated remaining credit (src.llm.cost) is below this, USD")
    args = ap.parse_args(argv)
    stats = run(args.source, limit=args.limit, langs=[l.strip() for l in args.langs.split(",")],
                mix=parse_mix(args.mix), seed=args.seed, batch_size=args.batch_size, workers=args.workers,
                dry_run=args.dry_run, all_aya=args.all_aya, min_budget_usd=args.min_budget,
                new=args.new, chunk=args.chunk, labels=_label_list(args.labels),
                models=_models(args.models), name_pools=not args.no_name_pools, match=args.match)
    print(json.dumps(dict(sorted(stats.items())), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
