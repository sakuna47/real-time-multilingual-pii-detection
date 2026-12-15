"""Fine-tune XLM-R for PII token classification.

    # stage A: English PII (optional; the ablation compares with and without it)
    python -m src.ner.train --train data/splits/english_pii/train.jsonl --validate data/splits/english_pii/validate.jsonl \
        --out data/models/xlmr_a --epochs 1
    # stage B: Sri Lankan data, starting from stage A
    python -m src.ner.train --init data/models/xlmr_a/best --out data/models/xlmr_b --epochs 5
    # learning curve: same command with --fraction 0.25 / 0.5 / 0.75

Each epoch is scored on validate with exact spans; the best epoch is kept in <out>/best. The test split is never
read here. <out>/last holds everything needed to continue: run the same command again after a Colab disconnect.
Plain PyTorch loop, so it does not depend on the Trainer API of one transformers version.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

from ..common.paths import data_root
from ..common.runinfo import git_commit, utc_now
from .data import BASE_MODEL, IGNORE, LABEL2ID, LABELS, MAX_LEN, STRIDE, features, load
from .predict import Tagger, amp_dtype, pad, score

# settings that must match for a run to be resumed
RESUME_KEYS = ("train", "validate", "init", "epochs", "batch_size", "accumulate", "lr", "head_lr", "warmup",
               "weight_decay", "max_len", "stride", "seed", "fraction", "limit")


def batches(feats: list[dict], size: int, rng: random.Random) -> list[list[dict]]:
    """Random batches of windows with similar lengths (less padding)."""
    order = list(range(len(feats)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), size * 50):
        pool = sorted(order[i:i + size * 50], key=lambda j: len(feats[j]["input_ids"]))
        out += [[feats[j] for j in pool[k:k + size]] for k in range(0, len(pool), size)]
    rng.shuffle(out)
    return out


def param_groups(model, lr: float, head_lr: float, weight_decay: float) -> list[dict]:
    """The new classification head learns faster than the pre-trained encoder; no decay on biases and norms."""
    groups: dict[tuple, list] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            rate = head_lr if name.startswith("classifier") else lr
            decay = 0.0 if p.ndim < 2 else weight_decay
            groups.setdefault((rate, decay), []).append(p)
    return [{"params": ps, "lr": rate, "weight_decay": wd} for (rate, wd), ps in groups.items()]


def _save(model, tokenizer, folder: Path, meta: dict, state: dict | None = None) -> None:
    """Write to a temporary folder first, so a disconnect cannot leave a half-written model."""
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    (tmp / "training.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if state:
        import torch
        torch.save(state, tmp / "state.pt")
    shutil.rmtree(folder, ignore_errors=True)
    tmp.rename(folder)


def train(cfg: dict, model=None, tokenizer=None) -> dict:
    """`model` and `tokenizer` can be passed in by tests; otherwise they are loaded from cfg["init"]."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    on_gpu = str(device).startswith("cuda")
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    last, state = out / "last", None
    if (last / "state.pt").exists():
        saved = json.loads((last / "training.json").read_text(encoding="utf-8"))
        diff = [k for k in RESUME_KEYS if saved["config"].get(k) != cfg.get(k)]
        if diff:
            raise SystemExit(f"{out} holds a run with different settings ({', '.join(diff)}): use another --out")
        state = torch.load(last / "state.pt", map_location="cpu", weights_only=True)
        print(f"resuming after epoch {state['epoch']}", flush=True)
        if state["epoch"] >= cfg["epochs"]:
            print("this run is already finished", flush=True)
            return saved

    source = last if state else cfg["init"]
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(source)
    if model is None or state:
        model = AutoModelForTokenClassification.from_pretrained(
            source, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    model.to(device)

    train_recs = load(cfg["train"], cfg["fraction"], cfg["limit"])
    val_recs = load(cfg["validate"], limit=cfg["limit"])
    feats = features(tokenizer, train_recs, cfg["max_len"], cfg["stride"])
    per_epoch = math.ceil(math.ceil(len(feats) / cfg["batch_size"]) / cfg["accumulate"])
    total = max(1, per_epoch * cfg["epochs"])
    warm = max(1, int(total * cfg["warmup"]))
    print(f"{len(train_recs)} train records ({len(feats)} windows), {len(val_recs)} validate records, "
          f"{total} steps on {device}", flush=True)

    opt = torch.optim.AdamW(param_groups(model, cfg["lr"], cfg["head_lr"], cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    dtype = amp_dtype(torch) if on_gpu else None
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    history, best, start = [], -1.0, 0
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        history, best, start = saved["history"], saved["best_f1"], state["epoch"]

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    for epoch in range(start + 1, cfg["epochs"] + 1):
        model.train()
        t0, seen, run_loss = time.time(), 0, 0.0
        todo = batches(feats, cfg["batch_size"], random.Random(f"{cfg['seed']}:{epoch}"))
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(todo, 1):
            ids, mask = pad([f["input_ids"] for f in b], tokenizer.pad_token_id, torch)
            y, _ = pad([f["labels"] for f in b], IGNORE, torch)
            with torch.autocast("cuda" if on_gpu else "cpu", dtype=dtype, enabled=on_gpu):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                loss = loss_fn(logits.float().view(-1, len(LABELS)), y.to(device).view(-1))
            if not torch.isfinite(loss) and not scaler.is_enabled():
                raise SystemExit(f"loss is {loss.item()} at epoch {epoch}, batch {i}: lower --lr")
            scaler.scale(loss / cfg["accumulate"]).backward()
            run_loss += loss.item()
            seen += 1
            if i % cfg["accumulate"] == 0 or i == len(todo):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if i % 100 == 0:
                eta = (time.time() - t0) / i * (len(todo) - i) / 60
                print(f"  epoch {epoch} batch {i}/{len(todo)} loss {run_loss / seen:.4f} "
                      f"({eta:.0f} min left in this epoch)", flush=True)
        tagger = Tagger(model, tokenizer, device, cfg["max_len"], cfg["stride"])
        rep = score(val_recs, tagger.batch([r["text"] for r in val_recs]))
        f1 = rep["micro"]["f1"]
        history.append({"epoch": epoch, "loss": round(run_loss / max(1, seen), 5), "minutes": round((time.time() - t0) / 60, 1),
                        "validate_micro": rep["micro"], "validate_macro_f1": rep["macro_f1"],
                        "validate_hard_negative_fpr": rep["hard_negatives"]["false_positive_rate"]})
        print(json.dumps(history[-1]), flush=True)
        meta = {"config": cfg, "git_commit": git_commit(), "finished_at": utc_now(), "labels": LABELS,
                "train_records": len(train_recs), "windows": len(feats), "history": history,
                "best_f1": max(best, f1), "best_epoch": max(history, key=lambda h: h["validate_micro"]["f1"])["epoch"]}
        if f1 > best:
            best = f1
            _save(model, tokenizer, out / "best", {**meta, "validate": rep})
        _save(model, tokenizer, last, meta, {"epoch": epoch, "opt": opt.state_dict(), "sched": sched.state_dict(),
                                             "scaler": scaler.state_dict()})
    return meta


def parse(argv: list[str] | None = None) -> dict:
    sl = data_root() / "splits" / "sri_lankan"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(sl / "train.jsonl"))
    ap.add_argument("--validate", default=str(sl / "dev.jsonl"))
    ap.add_argument("--init", default=BASE_MODEL, help="base model, or the best/ folder of an earlier stage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accumulate", type=int, default=1, help="batches per optimiser step")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.1, help="share of steps with a rising learning rate")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training groups (learning curve)")
    ap.add_argument("--limit", type=int, help="only N train and N validate records (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device")
    return vars(ap.parse_args(argv))


if __name__ == "__main__":
    cfg = parse()
    if "test" in Path(cfg["train"]).stem or "test" in Path(cfg["validate"]).stem:
        raise SystemExit("the test split must not be used for training or model selection")
    r = train(cfg)
    print(f"best epoch {r['best_epoch']}: validate F1 {r['best_f1']}")
    sys.exit(0)
