"""Synthetic payment card numbers (Luhn-valid) and CVVs.

Prefixes are payment processors' published *test* card BINs (Stripe testing docs: Visa 424242 / 400000,
Mastercard 555555 / 222300 / 520082, Amex 378282 / 371449), so generated numbers are not real cards.
The remaining digits are random and the last digit is the Luhn check digit.

    card = card_for("per-42-000913")
    text, fmt = render(card, rng)    # "4242 4281 9375 0126", "card:spaced"
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

# (network, BIN prefix, length)
TEST_BINS = [
    ("visa", "424242", 16), ("visa", "400000", 16),
    ("mastercard", "555555", 16), ("mastercard", "222300", 16), ("mastercard", "520082", 16),
    ("amex", "378282", 15), ("amex", "371449", 15),
]
TEST_BIN_SOURCE = "https://docs.stripe.com/testing (test card numbers)"


def luhn_check_digit(partial: str) -> str:
    """Check digit to append to `partial` (digits only)."""
    total = 0
    for i, ch in enumerate(reversed(partial)):
        d = int(ch)
        if i % 2 == 0:          # these positions are doubled once the check digit is appended
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def luhn_valid(number: str) -> bool:
    digits = re.sub(r"[ -]", "", number)
    if not digits.isdigit() or len(digits) < 12:
        return False
    return luhn_check_digit(digits[:-1]) == digits[-1]


@dataclass(frozen=True)
class Card:
    network: str
    number: str     # digits only
    cvv: str


def make_number(rng: random.Random, network: str | None = None) -> tuple[str, str]:
    choices = [b for b in TEST_BINS if network in (None, b[0])]
    net, prefix, length = rng.choice(choices)
    body = prefix + "".join(str(rng.randint(0, 9)) for _ in range(length - len(prefix) - 1))
    return net, body + luhn_check_digit(body)


def card_for(persona_id: str, n: int = 0) -> Card:
    """Card n of a persona, deterministic; own RNG so earlier persona fields never change."""
    rng = random.Random(f"{persona_id}:v2:card:{n}")
    net, number = make_number(rng)
    cvv = f"{rng.randint(0, 9999):04d}" if net == "amex" else f"{rng.randint(0, 999):03d}"
    return Card(network=net, number=number, cvv=cvv)


def _groups(number: str) -> list[str]:
    if len(number) == 15:                       # Amex 4-6-5
        return [number[:4], number[4:10], number[10:]]
    return [number[i:i + 4] for i in range(0, len(number), 4)]


FORMATS = {
    "spaced": lambda n: " ".join(_groups(n)),
    "dashed": lambda n: "-".join(_groups(n)),
    "plain": lambda n: n,
}
FORMAT_WEIGHTS = {"spaced": 5, "dashed": 2, "plain": 3}


def render(card: Card, rng: random.Random, fmt: str | None = None) -> tuple[str, str]:
    fmt = fmt or rng.choices(list(FORMAT_WEIGHTS), weights=list(FORMAT_WEIGHTS.values()))[0]
    return FORMATS[fmt](card.number), f"card:{card.network}_{fmt}"


# Regex-friendly pattern for the L1 engine and the checks: 13-19 digits, optionally grouped.
CARD_RE = re.compile(r"^(?:\d{4}[ -]?\d{6}[ -]?\d{5}|\d{4}(?:[ -]?\d{4}){3}|\d{13,19})$")
