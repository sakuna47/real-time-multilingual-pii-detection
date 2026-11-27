"""Tests for the 2026-11-26 dataset fixes: held-out name pools, TIN, Tamil-mixed negatives, leakage report.
Run with `python tests/test_offpeak_fixes.py` or pytest."""

import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PII_DATA_ROOT"] = tempfile.mkdtemp(prefix="pii_test_")

from src.pii_data.leakage import report  # noqa: E402
from src.pii_data.record import training_label, validate_record  # noqa: E402
from src.pii_data.split import split_of  # noqa: E402
from src.sl_gen import negatives, values, varieties  # noqa: E402
from src.sl_gen.personas import PersonaFactory, name_pool, pool_for  # noqa: E402


def test_name_pools_are_disjoint_and_cover_all():
    tr, ho = PersonaFactory(seed=1, pool="train"), PersonaFactory(seed=1, pool="heldout")
    allf = PersonaFactory(seed=1)
    for attr in ("surnames", "places"):
        a = {r["latin"] for r in getattr(tr, attr)}
        b = {r["latin"] for r in getattr(ho, attr)}
        assert a and b and not (a & b), attr
        assert a | b == {r["latin"] for r in getattr(allf, attr)}, attr
    share = len(ho.surnames) / len(allf.surnames)
    assert 0.12 < share < 0.30, share
    for female in (True, False):
        assert ho.first_by_gender[female] and tr.first_by_gender[female]


def test_persona_from_pool_uses_only_that_pool():
    ho = PersonaFactory(seed=3, pool="heldout")
    for k in range(200):
        p = ho.make(k)
        assert name_pool(p.first) == "heldout" and name_pool(p.last) == "heldout"
        assert name_pool(p.place) == "heldout"


def test_pool_follows_split():
    for g in (f"nemotron:en:{i}" for i in range(500)):
        assert (pool_for(g) == "train") == (split_of(g) == "train")


def test_tin_for_other_id():
    p = PersonaFactory(seed=2).make(0)
    for k in range(40):
        text, fmt = values.render("ID_NUMBER", "OTHER", p, varieties.get("si"), random.Random(k))
        assert fmt in ("id:tin", "id:tin_hyphen") and re.fullmatch(r"\d{9}|\d{8}-\d", text), text
    span = {"label": "ID_NUMBER", "subtype": "OTHER", "value": "123456789"}
    assert training_label(span, "xlmr") == "ID_NUMBER"          # not NIC


def test_tamil_mix_clauses_cover_all_kinds_and_scripts():
    kinds = set(negatives.CLAUSES) | set(negatives.CLAUSES_V2)
    assert set(negatives.CLAUSES_TA_MIX) == kinds
    for kind, by_var in negatives.CLAUSES_TA_MIX.items():
        assert re.search(r"[஀-௿]", by_var["ta-en"]), kind          # Tamil script + English
        assert not re.search(r"[஀-௿]", by_var["ta-rom"]), kind     # romanised: no Tamil script


def test_tamil_mix_records_are_valid():
    rng = random.Random(0)
    for variety, text in [("ta-en", "நாளை office-க்கு போக வேண்டும்"), ("ta-rom", "naalaikku office pogaNum")]:
        for _ in range(20):
            rec = negatives.make("aya:ta:abc", text, {"dataset": "x", "license": "y"}, variety, rng,
                                 clauses=negatives.CLAUSES_TA_MIX, id_suffix="-mix")
            assert rec and validate_record(rec) == [] and rec["spans"] == []
            assert rec["id"].endswith(f"-{variety}-mix")


def test_heldout_clauses_cover_every_kind_and_variety_and_differ():
    trains = {**negatives.CLAUSES, **negatives.CLAUSES_V2}
    for kind, by_var in negatives.HELDOUT.items():
        assert set(by_var) == {"si", "ta", "si-en", "si-rom", "ta-en", "ta-rom"}, kind
        for v, clause in by_var.items():
            assert clause.count("{X}") == 1
            old = trains.get(kind, {}).get(v) or negatives.CLAUSES_TA_MIX[kind].get(v)
            assert clause != old, (kind, v)
        assert re.search(r"[஀-௿]", by_var["ta-en"]) and not re.search(r"[஀-௿]", by_var["ta-rom"])
    assert set(negatives.HELDOUT) == set(trains) == set(negatives.CLAUSES_TA_MIX)


def test_make_uses_heldout_clause_only_for_validate_and_test_groups():
    seen = {"train": 0, "heldout": 0}
    for i in range(300):
        base = f"aya:si:b{i}"
        rec = negatives.make(base, "මම ගෙදර යනවා.", {"dataset": "x", "license": "y"}, "si", random.Random(i))
        assert rec and validate_record(rec) == []
        held = negatives.is_heldout(base)
        assert rec["origin"]["template_id"].endswith(":heldout") == held
        assert rec["ext"]["clause_set"] == ("heldout" if held else "train")
        seen["heldout" if held else "train"] += 1
    assert seen["train"] > 150 and seen["heldout"] > 90      # negatives: 60% train since 2026-11-27


def test_swap_clause_matches_fresh_make():
    """Rewriting an old record in place gives the same text as generating it with the held-out rule."""
    for i in range(400):
        base = f"aya:ta:s{i}"
        if not negatives.is_heldout(base):
            continue
        fresh = negatives.make(base, "நாளை மழை பெய்யும்.", {"dataset": "x", "license": "y"}, "ta", random.Random(i))
        # build the "old" record as the training table would have, then swap
        kind = fresh["ext"]["distractor_kind"]
        d = fresh["distractors"][0]
        value = fresh["text"][d["start"]:d["end"]]
        pre, suf = negatives.CLAUSES[kind]["ta"].split("{X}")
        old_text = "நாளை மழை பெய்யும். " + pre + value + suf
        old = json.loads(json.dumps(fresh))
        old.update(text=old_text)
        old["distractors"][0].update(start=len("நாளை மழை பெய்யும். " + pre), end=len("நாளை மழை பெய்யும். " + pre + value))
        old["origin"]["template_id"] = f"neg:{kind}:ta"
        swapped = negatives._swap_clause(old, negatives.CLAUSES)
        assert swapped["text"] == fresh["text"] and swapped["distractors"] == fresh["distractors"]


def test_leakage_report_counts_seen_values():
    d = Path(tempfile.mkdtemp())
    base = {"schema_version": "1.2", "label_set": "v1", "tags": [], "ext": {"variety": "si"}}
    def rec(name):
        return {**base, "id": f"x:si:{name}", "text": f"I am {name}",
                "spans": [{"start": 5, "end": 5 + len(name), "label": "PERSON", "value": name}]}
    (d / "train.jsonl").write_text(json.dumps(rec("Kasun")) + "\n", encoding="utf-8")
    (d / "dev.jsonl").write_text("", encoding="utf-8")
    (d / "test.jsonl").write_text(json.dumps(rec("Kasun")) + "\n" + json.dumps(rec("Nimal")) + "\n", encoding="utf-8")
    r = report(d)
    assert r["test_values_seen_in_train"]["PERSON"] == {"test_spans": 2, "seen_in_train": 1, "share": 0.5}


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
