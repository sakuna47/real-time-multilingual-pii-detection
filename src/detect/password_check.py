"""What the password rule covers, with and without it, on made-up prompts (resources/checks/passwords.json).

    python -m src.detect.password_check [--model data/models/xlmr_b3]

The prompts were written before the rule, by the same author, because no split holds a password without symbols. They show what the
rule covers; they are no accuracy for real prompts. False alarms are better measured on validate (src/detect/evaluate_merge.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..common.paths import REPO_ROOT, path
from .merge import MERGE_VERSION, merge
from .regex_engine import detect

EXAMPLES = REPO_ROOT / "resources" / "checks" / "passwords.json"
GROUPS = {"digits": "with digits, after a password word", "letters": "letters only", "order": "the password comes first", "none": "no password in it"}


def load() -> list[dict]:
    return json.loads(EXAMPLES.read_text(encoding="utf-8"))["examples"]


def found(text: str, spans: list[dict] | None, rule: bool = True) -> list[tuple[int, int]]:
    """Passwords in the merged answer. `rule` = False leaves the password rule out, as in merger 1.0."""
    first = [d for d in detect(text, 0) if rule or d.label != "PASSWORD"]
    return [(d.start, d.end) for d in merge(text, first, spans) if d.label == "PASSWORD"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m src.detect.password_check")
    p.add_argument("--model", type=Path, default=path("models", "xlmr_b3"))
    from ..ner.predict import Tagger
    examples, tagger = load(), Tagger.load(p.parse_args(argv).model)
    answers = tagger.batch([e["text"] for e in examples])
    print(f"merger {MERGE_VERSION}: prompts with the exact password found (last row: prompts with a false password)\n{'':40}{'n':>4}{'without rule':>14}{'with rule':>11}")
    wrong = []
    for group, name in GROUPS.items():
        rows = [(e, [found(e["text"], a, rule) for rule in (False, True)]) for e, a in zip(examples, answers) if e["group"] == group]
        good = lambda e, f: bool(f) if group == "none" else f == [tuple(e["password"])]  # noqa: E731
        print(f"{name:40}{len(rows):4}{sum(good(e, f[0]) for e, f in rows):14}{sum(good(e, f[1]) for e, f in rows):11}")
        wrong += [(group, e["text"], [e["text"][a:b] for a, b in f[1]]) for e, f in rows if good(e, f[1]) == (group == "none")]
    print("\nstill wrong with the rule:")
    for group, text, got in wrong:
        print(f"  {group:8}{text}   -> {got}")


if __name__ == "__main__":
    main()
