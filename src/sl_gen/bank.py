"""Synthetic Sri Lankan bank account numbers.

Lengths per bank come from resources/sl/banks.csv (HSBC Sri Lanka "bank-wise account number format"
list and the LankaPay CEFTS page; see source_ref). Digits are random: these are not real accounts.
Bank names in Sinhala/Tamil in banks.csv are agent-written and need native review.

    acc = account_for("per-42-000913")       # deterministic per persona
    text, fmt = render(acc, rng)              # "0010 1001 1327", "bank:grouped"
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from pathlib import Path

from .resources import RES_DIR, load, res_dir


@dataclass(frozen=True)
class Account:
    bank: str          # key in banks.csv
    number: str        # digits only


def banks(directory: str | None = None) -> tuple[dict, ...]:
    """banks.csv from the resources folder; falls back to the committed copy (test fixture folders
    built with `resources.build` do not contain it)."""
    d = directory or str(res_dir())
    if not (Path(d) / "banks.csv").exists():
        d = str(RES_DIR)
    return load("banks", d)


def account_for(persona_id: str, n: int = 0, directory: str | None = None) -> Account:
    """Account n of a persona. Uses its own RNG, so persona fields made earlier never change."""
    rng = random.Random(f"{persona_id}:v2:bank:{n}")
    b = rng.choice(banks(directory))
    digits = int(b["digits"])
    number = str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(digits - 1))
    if rng.random() < 0.3:                 # many SL account numbers start with a 0-padded branch part
        number = "00" + number[2:]
    return Account(bank=b["key"], number=number)


def _grouped(s: str) -> str:
    return " ".join(s[i:i + 4] for i in range(0, len(s), 4))


def _dashed(s: str) -> str:
    cut = 3 if len(s) <= 12 else 4
    return f"{s[:cut]}-{s[cut:]}"


FORMATS = {"plain": lambda s: s, "grouped": _grouped, "dashed": _dashed}
FORMAT_WEIGHTS = {"plain": 6, "grouped": 2, "dashed": 2}


def render(acc: Account, rng: random.Random, fmt: str | None = None) -> tuple[str, str]:
    fmt = fmt or rng.choices(list(FORMAT_WEIGHTS), weights=list(FORMAT_WEIGHTS.values()))[0]
    if fmt == "grouped" and len(acc.number) % 4:     # "8537 4017 32" looks wrong: only group 12-digit numbers
        fmt = "plain"
    return FORMATS[fmt](acc.number), f"bank:{fmt}"


def bank_name(key: str, col: str, rng: random.Random, directory: str | None = None) -> str:
    """Bank name in a script column (latin | sinhala | tamil); Latin may use the short form."""
    row = next(b for b in banks(directory) if b["key"] == key)
    if col == "latin":
        return rng.choice([row["latin"], row["latin_short"]])
    return row[col]


def digits_only(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def valid_length(text: str, directory: str | None = None) -> bool:
    return len(digits_only(text)) in {int(b["digits"]) for b in banks(directory)}
