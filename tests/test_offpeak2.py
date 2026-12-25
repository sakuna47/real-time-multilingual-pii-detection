"""Tests for the 2026-11-27 fixes (issues 17-20): per-kind split shares, the leakage gates, re-drawing
validate/test values seen in train, dropping stale review verdicts, and the source text filter.
Run with `python tests/test_offpeak2.py` or pytest."""

import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PII_DATA_ROOT"] = tempfile.mkdtemp(prefix="pii_test_")

from src.pii_data import split as splitmod  # noqa: E402
from src.pii_data.leakage import GATES, gate, report  # noqa: E402
from src.pii_data.split import shares_for, split_of  # noqa: E402
from src.sl_gen import negatives, varieties  # noqa: E402
from src.sl_gen.personas import PersonaFactory, pool_for  # noqa: E402
from src.translate import refill  # noqa: E402
from src.translate.fill import fill  # noqa: E402
from src.validate import checks  # noqa: E402

GROUPS = [f"{src}:en:{i:05d}" for src in ("nemotron", "wildchat", "aya") for i in range(3000)]


def _old_split(group: str) -> str:   # the split rule before 2026-11-27 (80/10/10 for everything)
    return split_of(group, 0.8, 0.1)


def test_shares_per_kind():
    assert shares_for("nemotron:en:1") == (0.8, 0.1)
    assert shares_for("wildchat:en:abc") == shares_for("aya:si:1") == (0.3, 0.3)
    assert shares_for("aya:ta:1", negative=True) == (0.6, 0.15)
    c = {s: 0 for s in ("train", "dev", "test")}
    for g in GROUPS[3000:6000]:
        c[split_of(g)] += 1
    assert 0.35 < c["test"] / 3000 < 0.45, c


def test_old_test_records_stay_in_test():
    for g in GROUPS:
        for negative in (False, True):
            if _old_split(g) == "test":
                assert split_of(g, negative=negative) == "test", g
            if _old_split(g) != "train":
                assert split_of(g, negative=negative) != "train", g


def test_pools_and_heldout_negatives_follow_new_shares():
    for g in GROUPS[3000:3400]:
        assert (pool_for(g) == "train") == (split_of(g) == "train")
        assert negatives.is_heldout(g) == (split_of(g, negative=True) != "train")


def _split_folder(train: list, test: list) -> Path:
    d = Path(tempfile.mkdtemp())
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train), encoding="utf-8")
    (d / "dev.jsonl").write_text("", encoding="utf-8")
    (d / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test), encoding="utf-8")
    return d


def _rec(rid: str, name: str) -> dict:
    return {"id": rid, "text": f"I am {name}", "tags": [], "ext": {"variety": "si"},
            "spans": [{"start": 5, "end": 5 + len(name), "label": "PERSON", "value": name}]}


def test_gate_reports_each_issue():
    d = _split_folder([_rec("nemotron-tr:si:1", "Kasun")],
                      [_rec("nemotron-tr:si:2", "Kasun"), _rec("wildchat-tr:si:3", "Nimal")])
    r = report(d)
    assert r["test_real_prompt_share"] == 0.5
    fails = gate(r)
    assert any(f.startswith("#17 PERSON") for f in fails)
    assert any(f.startswith("#19 PERSON") for f in fails)          # 2 test spans < 100
    assert not any(f.startswith("#18") for f in fails)             # 50% >= 40%
    assert sum(f.startswith("#20") for f in fails) == 6            # no negatives in any variety
    loose = {**GATES, "max_seen_share": 1.0, "min_test_spans": 0, "min_test_negatives_per_variety": 0}
    assert gate(r, loose) == []


SLOTS = {"{PERSON_1}": {"label": "PERSON", "subtype": None, "entity": "p1", "part": "full"},
         "{ID_NUMBER_1}": {"label": "ID_NUMBER", "subtype": None, "entity": "primary", "part": "full"},
         "{DOB_1}": {"label": "DOB", "subtype": None, "entity": "primary", "part": "full"},
         "{IP_ADDRESS_1}": {"label": "IP_ADDRESS", "subtype": None, "entity": "primary", "part": "full"}}
MASKED = "{PERSON_1} NIC {ID_NUMBER_1} DOB {DOB_1} IP {IP_ADDRESS_1}"


def _generated(seed_key_parent: str = "wildchat:en:x1") -> dict:
    v = varieties.get("si-rom")
    filled, err = fill(MASKED, SLOTS, v, PersonaFactory(seed=42), seed_key=f"42:{seed_key_parent}")
    assert err is None
    return {"id": "wildchat-tr:si:x1-si-rom", "text": filled["text"], "spans": filled["spans"],
            "schema_version": "1.2", "label_set": "v1", "language": filled["language"], "domain": "chat_prompt",
            "region": "LK", "origin": {"method": "translated_placeholder", "dataset": "allenai/WildChat-1M", "source_id": "x1",
                       "parent_id": seed_key_parent, "template_id": None, "license": "ODC-BY"},
            "generation": {"seed": 42, "persona_id": None}, "validation": {"status": "auto_passed"},
            "group": seed_key_parent, "tags": [],
            "ext": {"variety": "si-rom", "masked_target": MASKED, "value_formats": filled["formats"],
                    "persona_ids": filled["persona_ids"]}}


def test_refill_redraws_until_no_value_is_avoided():
    rec = _generated()
    factory = PersonaFactory(seed=42)
    same, why = refill.refill_record(rec, None, factory)
    assert same is not None and same["text"] == rec["text"], why
    avoid = refill.span_values(rec)
    new, why = refill.refill_record(rec, None, factory, avoid=avoid)
    assert new is not None, why
    assert not (refill.span_values(new) & avoid)
    assert new["generation"]["filler"]["redraw"] >= 1
    assert "nic_dob_consistent" in new["tags"]          # re-drawn values still agree with each other


def test_refill_reports_values_it_cannot_avoid():
    rec = _generated()
    old = refill.REDRAW_TRIES
    refill.REDRAW_TRIES = 1                              # attempt 0 always reproduces the old values
    try:
        new, why = refill.refill_record(rec, None, PersonaFactory(seed=42), avoid=refill.span_values(rec))
    finally:
        refill.REDRAW_TRIES = old
    assert new is None and why == "still_leaking"


def test_checks_drop_verdict_when_text_changed():
    root = Path(tempfile.mkdtemp())
    src, dst = root / "gen", root / "val"
    src.mkdir()
    dst.mkdir()
    rec = _generated()
    reviewed = {**rec, "validation": {"status": "human_verified", "human": {"verdict": "pass"}}}
    (dst / "x.jsonl").write_text(json.dumps(reviewed) + "\n", encoding="utf-8")
    (src / "x.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    checks.run(src, dst)
    kept = json.loads((dst / "x.jsonl").read_text(encoding="utf-8"))
    assert kept["validation"].get("human") and "changed_after_review" not in kept["tags"]
    changed = {**rec, "text": rec["text"] + " ", "id": rec["id"]}
    changed["text"] = rec["text"].replace(" NIC ", " NIC: ")
    shift = 1
    changed["spans"] = [dict(sp) for sp in rec["spans"]]
    nic_at = rec["text"].index(" NIC ") + 5
    for sp in changed["spans"]:
        if sp["start"] >= nic_at:
            sp["start"] += shift
            sp["end"] += shift
    (src / "x.jsonl").write_text(json.dumps(changed) + "\n", encoding="utf-8")
    report_ = checks.run(src, dst)
    after = json.loads((dst / "x.jsonl").read_text(encoding="utf-8"))
    assert not after["validation"].get("human") and "changed_after_review" in after["tags"]
    assert report_["changed_after_review"] == [rec["id"]]
    checks.run(src, dst)                                   # a second run must not forget the re-review tag
    again = json.loads(next(dst.rglob("*.jsonl")).read_text(encoding="utf-8").splitlines()[0])
    assert "changed_after_review" in again["tags"]


def test_load_source_match_filter():
    from src.common.paths import sources_dir
    from src.translate import pipeline
    d = sources_dir("wildchat")
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"wildchat:en:{i}", "text": t, "spans": [], "tags": [], "language": {"primary": "en"}}
            for i, t in enumerate(["Help me renew my passport please", "Write a poem about rain",
                                   "My driving licence expired, what now?"])]
    (d / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    got = pipeline.load_source("wildchat", limit=None, seed=1, match=r"passport|driv\w* licen[cs]e")
    assert sorted(r["id"] for r in got) == ["wildchat:en:0", "wildchat:en:2"]


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if failed else 0)
