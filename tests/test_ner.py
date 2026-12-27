"""Tests for the XLM-R layer (src/ner). Offline: uses a tiny random model and a character tokenizer.
Run with `python tests/test_ner.py` or pytest. Skipped if torch/transformers are not installed."""

import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForTokenClassification
except ImportError:
    print("SKIP tests/test_ner.py: torch or transformers is not installed")
    sys.exit(0)

from src.ner import train as T  # noqa: E402
from src.ner.data import (IGNORE, LABEL2ID, LABELS, decode, encode, features, gold_spans, load, merge_windows,  # noqa: E402
                          roundtrip, token_labels, trim_punctuation)
from src.ner.english import family  # noqa: E402
from src.ner.predict import Tagger, score  # noqa: E402

NAMES = ["Kamal", "Nimal", "කමල්", "குமார்"]


def char_tokenizer():
    chars = sorted({c for n in NAMES for c in n} | set("abcdefghijklmnopqrstuvwxyz0123456789 .,@+-:()"))
    vocab = {c: i for i, c in enumerate(["<s>", "<pad>", "</s>", "<unk>"] + chars)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    t.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")


def tiny(tok):
    torch.manual_seed(0)
    return XLMRobertaForTokenClassification(XLMRobertaConfig(
        vocab_size=len(tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
        max_position_embeddings=140, pad_token_id=1, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))


def rec(i, text, spans, tags=(), **kw):
    return {"id": f"t:si:{i}", "group": f"g{i}", "text": text, "tags": list(tags), "ext": {"variety": "si"},
            "spans": [{"start": s, "end": e, "label": k, "subtype": sub} for s, e, k, sub in spans], **kw}


def make(n, seed):
    rng, out = random.Random(seed), []
    for i in range(n):
        name, num = rng.choice(NAMES), "07" + "".join(rng.choice("0123456789") for _ in range(8))
        text = f"i am {name}, call {num}."
        a, b = text.index(name), text.index(num)
        out.append(rec(f"{seed}-{i}", text, [(a, a + len(name), "PERSON", None), (b, b + 10, "PHONE", "MOBILE")]))
    return out


def write(folder, name, records):
    p = Path(folder) / name
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    return str(p)


def config(d, out, **kw):
    return {**T.parse(["--train", write(d, "tr.jsonl", make(48, 1)), "--validate", write(d, "va.jsonl", make(12, 2)),
                       "--init", "unused", "--out", str(Path(d) / out), "--epochs", "3", "--batch-size", "8", "--lr", "5e-3",
                       "--head-lr", "5e-3", "--max-len", "128", "--stride", "16", "--device", "cpu"]), **kw}


def test_labels_are_the_12_poster_types():
    assert len(LABELS) == 25 and LABELS[0] == "O" and "B-NIC" in LABEL2ID
    assert not any("CREDIT_CARD" in k or "VEHICLE" in k for k in LABELS)
    r = rec(1, "921234567V 4242", [(0, 10, "ID_NUMBER", "NIC_OLD"), (11, 15, "CREDIT_CARD", "NUMBER")])
    assert gold_spans(r) == [(0, 10, "NIC")]


def test_token_labels_glued_punctuation_and_endings():
    spans = [(0, 3, "PHONE")]
    assert [LABELS[y] for y in token_labels("077.", [(0, 2), (2, 4)], spans)] == ["B-PHONE", "I-PHONE"]
    assert [LABELS[y] for y in token_labels("077ta", [(0, 3), (3, 5)], spans)] == ["B-PHONE", "O"]
    two = [(0, 2, "PERSON"), (3, 5, "PERSON")]
    assert [LABELS[y] for y in token_labels("ab cd", [(0, 2), (2, 5)], two)] == ["B-PERSON", "B-PERSON"]


def test_decode_trims_and_repairs():
    y = LABEL2ID
    got = decode("(077) 1.", [((0, 4), (y["B-PHONE"], .9)), ((4, 8), (y["I-PHONE"], .7))])
    assert got == [{"start": 0, "end": 7, "label": "PHONE", "score": 0.8}]
    got = decode("ab cd", [((0, 2), (y["I-PERSON"], 1.0)), ((2, 5), (y["I-EMAIL"], 1.0))])
    assert [(s["start"], s["end"], s["label"]) for s in got] == [(0, 2, "PERSON"), (3, 5, "EMAIL")]
    assert trim_punctuation("[[a.b]].", 0, 8, "PHONE") == (0, 7)
    assert trim_punctuation("x).", 0, 3, "PHONE") == (0, 1)
    assert trim_punctuation("ab!", 0, 3, "PASSWORD") == (0, 3)


def test_long_text_windows_keep_every_span():
    tok = char_tokenizer()
    text = "x " * 90 + "i am Kamal, call 0771234567. " + "y " * 90
    a, b = text.index("Kamal"), text.index("0771")
    r = rec(1, text, [(a, a + 5, "PERSON", None), (b, b + 10, "PHONE", "MOBILE")])
    for max_len in range(40, 60):                    # window edges fall at different places inside the spans
        wins = features(tok, [r], max_len, 16)
        assert len(wins) > 3 and all(len(w["input_ids"]) <= max_len for w in wins)
        assert roundtrip(tok, [r], max_len, 16)["recall_ceiling"] == 1.0, max_len
    first = [w for w in features(tok, [r], 40, 16)]
    assert all(w["labels"][0] == IGNORE == w["labels"][-1] for w in first)


def test_merge_windows_prefers_context():
    o = [(0, 1), (1, 2), (2, 3), (3, 4)]
    got = merge_windows([(o[:3], ["a0", "a1", "a2"]), (o[1:], ["b1", "b2", "b3"])])
    assert got == [((0, 1), "a0"), ((1, 2), "a1"), ((2, 3), "b2"), ((3, 4), "b3")]


def test_fraction_is_nested_and_by_group():
    with tempfile.TemporaryDirectory() as d:
        p = write(d, "a.jsonl", make(200, 3))
        a, b = ({r["id"] for r in load(p, f)} for f in (0.25, 0.5))
        assert a < b and 25 < len(a) < 75 and 70 < len(b) < 130
        assert len(load(p, limit=7)) == 7


def test_english_family_groups_parts_of_one_document():
    assert family("ai4p:en:53431B") == family("ai4p:53431A") == "ai4p:53431"
    assert family("nemotron:en:ab12") == "nemotron:en:ab12"


def test_score_counts():
    r1 = rec(1, "Kamal 077", [(0, 5, "PERSON", None), (6, 9, "PHONE", None)])
    neg = rec(2, "ref 0771234567", [], ["hard_negative"], distractors=[{"start": 4, "end": 14}])
    rep = score([r1, neg], [[{"start": 0, "end": 5, "label": "PERSON"}, {"start": 6, "end": 8, "label": "PHONE"}],
                            [{"start": 4, "end": 14, "label": "PHONE"}]])
    assert rep["by_type"]["PERSON"]["f1"] == 1.0 and rep["by_type"]["PHONE"]["overlap_recall"] == 1.0
    assert rep["micro"] == {"precision": 0.3333, "recall": 0.5, "f1": 0.4, "tp": 1, "fp": 2, "fn": 1}
    assert rep["hard_negatives"]["false_positive_rate"] == 1.0


def test_score_counts_lookalikes_beside_pii():
    r = rec(1, "Kamal 077 ref 0771234567", [(0, 5, "PERSON", None)], ["mixed"], distractors=[{"start": 14, "end": 24}])
    r["ext"].update(mix="lookalike_in_pii", distractor_kind="tracking_number")
    person = {"start": 0, "end": 5, "label": "PERSON"}
    good, bad = (score([r], [p])["mixed"] for p in ([person], [person, {"start": 14, "end": 24, "label": "PHONE"}]))
    assert (good["flagged"], bad["flagged"], bad["false_positive_rate"]) == (0, 1, 1.0)
    assert bad["by_kind"] == {"tracking_number": "1/1"} and bad["by_mix"]["lookalike_in_pii"]["fp"] == 1
    assert "mixed" not in score([rec(2, "Kamal", [])], [[]])


def test_error_analysis_names_each_mistake():
    from src.ner.errors import analyse
    text = "Kamal Perera 0774829163 ref 0759918664 Colombo ok"
    r = rec(1, text, [(0, 12, "PERSON", None), (13, 23, "PHONE", None), (39, 46, "LOCATION", None)], distractors=[{"start": 28, "end": 38}])
    clean = rec(2, "nothing here", [])
    say = lambda s, e, k: {"start": s, "end": e, "label": k, "score": 0.9}  # noqa: E731
    rep, _ = analyse([r, clean], {r["id"]: [say(0, 5, "PERSON"), say(13, 23, "NIC"), say(28, 38, "PHONE"), say(47, 49, "PERSON")], clean["id"]: []})
    assert rep["false_positives"]["by_reason"] == {"wrong edges": 1, "wrong type": 1, "look-alike": 1, "not labelled": 1}
    assert rep["values_missed_completely"]["by_type"] == {"LOCATION": 1}
    assert (rep["prompts"]["accuracy"], rep["prompts"]["false_flag_rate"], rep["prompts_fully_right"]) == (1.0, 0.0, 0.5)
    assert (rep["words"]["tp"], rep["words"]["fn"], rep["words"]["fp"], rep["words"]["tn"]) == (2, 2, 2, 3)


def test_training_learns_saves_and_reloads():
    tok = char_tokenizer()
    with tempfile.TemporaryDirectory() as d:
        r = T.train(config(d, "m", epochs=12), tiny(tok), tok)
        assert r["best_f1"] > 0.9, r["history"][-1]
        t = Tagger.load(Path(d) / "m" / "best", "cpu")
        text = "i am Nimal, call 0712345678."
        assert {(s["label"], text[s["start"]:s["end"]]) for s in t(text)} == {("PERSON", "Nimal"), ("PHONE", "0712345678")}
        assert t.batch([]) == [] and t.max_len == 128


def test_interrupted_run_resumes_to_the_same_weights():
    tok = char_tokenizer()
    with tempfile.TemporaryDirectory() as d:
        full = T.train(config(d, "full"), tiny(tok), tok)
        cfg, real = config(d, "cut"), T.batches
        calls = []

        def cut(*a):
            calls.append(1)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return real(*a)
        T.batches = cut
        try:
            T.train(cfg, tiny(tok), tok)
            raise AssertionError("should have been interrupted")
        except KeyboardInterrupt:
            pass
        finally:
            T.batches = real
        again = T.train(cfg)                          # a new process: everything comes from disk
        assert [h["validate_micro"] for h in again["history"]] == [h["validate_micro"] for h in full["history"]]
        a, b = (XLMRobertaForTokenClassification.from_pretrained(Path(d) / x / "last").state_dict() for x in ("full", "cut"))
        assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
        assert T.train(cfg)["best_f1"] == again["best_f1"]           # finished run: nothing is trained again
        try:
            T.train({**cfg, "lr": 1e-9})
            raise AssertionError("different settings must be refused")
        except SystemExit:
            pass


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    sys.exit(1 if failed else 0)
