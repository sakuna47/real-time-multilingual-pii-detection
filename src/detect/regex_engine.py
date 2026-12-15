"""L1: the regex engine. Finds PII that has a checkable format, and says why.

    from src.detect.regex_engine import detect
    for d in detect("NIC 199512345678, call 077 123 4567"):
        print(d.label, d.subtype, d.value, d.score, d.reasons)

    python -m src.detect.regex_engine "NIC 199512345678, call 077 123 4567"

Each rule has three steps: a pattern proposes a candidate, a validator checks what a pattern cannot
(NIC day code, Luhn, number plan, octet range), and context words (cues.py) decide ambiguous shapes.

Finds: ID_NUMBER (NIC_OLD, NIC_NEW), PHONE, EMAIL, IP_ADDRESS, CREDIT_CARD (NUMBER, CVV),
VEHICLE_NUMBER (PLATE, CHASSIS). Labels and subtypes are those of docs/DATA_FORMAT.md.

Offsets are code points into the text as given. `\\b` is not used: Sinhala and Tamil letters are word
characters to Python, so `\\b` fails on "0771234567ට" where an ending is attached to the number.
Standard library only.
"""

from __future__ import annotations

import ipaddress
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import date

from ..sl_gen.card import luhn_valid
from ..sl_gen.nic import decode
from ..sl_gen.phone import AREA_CODES, MOBILE_PREFIXES
from .cues import CUES, distance, names_it

ENGINE_VERSION = "1.0"


@dataclass(frozen=True)
class Detection:
    start: int
    end: int
    label: str
    subtype: str | None
    value: str
    score: float                 # rule confidence 0-1 (hand-set, not a probability)
    rule: str
    reasons: tuple[str, ...] = field(default=())
    layer: str = "L1"

    def to_dict(self) -> dict:
        return asdict(self)


# One-to-one replacements, so offsets do not move: odd spaces, dashes and full-width digits.
_NORMAL = {ord(c): " " for c in "    "}
_NORMAL |= {ord(c): "-" for c in "‐‑‒–−"}
_NORMAL |= {0xFF10 + i: str(i) for i in range(10)}

A = r"(?<![A-Za-z0-9])"          # start: not inside a Latin word or number
Z = r"(?![A-Za-z0-9])"           # end: the same; a Sinhala/Tamil ending may follow directly
NUM_A = r"(?<![A-Za-z0-9])(?<!\d[-.])"
NUM_Z = r"(?!\d)(?![-.]\d)"      # a romanised ending may be glued on ("0771234567ta")

# Romanised Sinhala/Tamil case endings people glue onto a value: "kamal@example.lkla", "10.1.2.3ku"
ENDINGS = r"(?:a|la|il|ku|kku|in|oda|ai|lerundhu|irundhu|nu|ta|ge|eka|ekata|eken|ekema|yi|da)"
TLDS = ("com", "org", "net", "edu", "gov", "info", "biz", "io", "lk", "in", "uk", "us", "au", "co")
_GLUED_TLD = re.compile(r"\.(" + "|".join(TLDS) + r")" + ENDINGS + r"$")

EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9](?:[A-Za-z0-9._%+'-]{0,62}[A-Za-z0-9_+-])?"
                   r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}")
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
NIC_OLD = re.compile(NUM_A + r"\d{9}[ -]?[VvXx]" + Z)
NIC_NEW = re.compile(NUM_A + r"(?:\d{12}|\d{4} \d{4} \d{4}|\d{4}-\d{4}-\d{4})" + NUM_Z)
_NSN = r"\d(?:[ .-]?\d){8}"
PHONE_INTL = re.compile(r"(?<![A-Za-z0-9+])(?:\(\+94\)|\+94|0094)[ .-]?(?:\(0\)[ ]?|0(?=\d{9}))?(" + _NSN + r")" + NUM_Z)
PHONE_LOCAL = re.compile(NUM_A + r"(?:\((0\d{2})\)[ .-]?(\d(?:[ .-]?\d){6})|0(" + _NSN + r"))" + NUM_Z)
PHONE_BARE = re.compile(NUM_A + r"(?:94(7\d{8})|(7\d[ -]?\d{3}[ -]?\d{4}))" + NUM_Z)
PHONE_FOREIGN = re.compile(r"(?<![A-Za-z0-9+])\+(?!94)[1-9]\d{0,2}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d(?:[ .-]?\d){5,12}" + NUM_Z)
CARD = re.compile(NUM_A + r"(?:\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{3})?|\d{4}([ -])\d{6}\2\d{4,5}|\d{13,19})" + NUM_Z)
IPV4 = re.compile(r"(?<![A-Za-z0-9.])\d{1,3}(?:\.\d{1,3}){3}(?=" + ENDINGS + r"(?![A-Za-z0-9])|(?![A-Za-z0-9]))(?!\.\d)")
IPV6 = re.compile(r"(?<![A-Za-z0-9:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?=" + ENDINGS + r"(?![A-Za-z0-9])|(?![A-Za-z0-9:]))")
# RFC 1918 home/office addresses: the same ones are reused everywhere, so they identify nobody
PRIVATE_NETS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
PROVINCE = r"(?:WP|CP|SP|NP|EP|NW|NC|UP|SG)"
PLATE_PROVINCE = re.compile(A + PROVINCE + r"[ -]{1,3}[A-Z]{2,3}[ -]{0,3}\d{4}" + Z)
PLATE_SERIES = re.compile(r"(?<![A-Za-z0-9-])[A-Z]{2,3}[ -]?\d{4}" + Z + r"(?!-\d)")
PLATE_NUMERIC = re.compile(r"(?<![A-Za-z0-9/.:,-])\d{1,3}[ -]\d{4}" + Z + r"(?![-/.:]\d)")
PLATE_SRI = re.compile(NUM_A + r"\d{1,2} ?(?:ශ්‍?රී|SRI|Sri) ?\d{4}" + Z)
# 2-3 capitals + 4 digits that are not plates: card and tax words, codes, months before a year
NOT_SERIES = {"CVV", "CVC", "CID", "PIN", "OTP", "NIC", "TIN", "VAT", "ISO", "LOT", "SKU", "REF", "INV", "PO",
              "ID", "NO", "RS", "LKR", "USD", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG",
              "SEP", "OCT", "NOV", "DEC", "GMT", "UTC", "AND", "THE"}
CVV = re.compile(r"(?<![A-Za-z0-9/.,:-])\d{3,4}" + Z + r"(?![-/.,:]\d)")
VIN = re.compile(A + r"(?=[A-Z0-9]{0,16}\d)(?=[A-Z0-9]{0,16}[A-Z])[A-HJ-NPR-Z0-9]{17}" + Z)
FRAME = re.compile(A + r"(?:[A-Z]{3}-)?(?=[A-Z0-9]{0,5}\d)[A-Z]{1,4}[A-Z0-9]{1,5}-\d{6,7}" + Z)


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def card_network(number: str) -> str | None:
    """Payment network from the published issuer (IIN) ranges and lengths, or None."""
    n, p2, p4 = len(number), int(number[:2]), int(number[:4])
    if number[0] == "4" and n in (13, 16, 19):
        return "Visa"
    if n == 16 and (51 <= p2 <= 55 or 2221 <= p4 <= 2720):
        return "Mastercard"
    if n == 15 and p2 in (34, 37):
        return "American Express"
    if n == 14 and (p2 in (36, 38, 39) or 3000 <= p4 <= 3059):
        return "Diners Club"
    if n in (16, 19) and (p4 == 6011 or p2 == 65 or 6440 <= p4 <= 6499):
        return "Discover"
    if n in (16, 19) and 3528 <= p4 <= 3589:
        return "JCB"
    if 16 <= n <= 19 and p2 == 62:
        return "UnionPay"
    return None


def _cut(m: re.Match, text: str, label: str, subtype: str | None, score: float, rule: str, *why: str) -> Detection:
    return Detection(m.start(), m.end(), label, subtype, text[m.start():m.end()], score, rule, tuple(why))


def _nic(t: str, text: str):
    for pattern, sub in ((NIC_OLD, "NIC_OLD"), (NIC_NEW, "NIC_NEW")):
        for m in pattern.finditer(t):
            try:
                d = decode(re.sub(r"[ -]", "", m.group()))
            except ValueError:
                continue
            if not 1900 <= d["year"] <= date.today().year - 14:     # a NIC is issued from about age 15
                continue
            why = [f"valid {d['format']} NIC format",
                   f"encodes birth date {d['year']}-{d['month']:02d}-{d['day']:02d} and sex "
                   f"{'female' if d['female'] else 'male'}"]
            if sub == "NIC_OLD":                                     # 9 digits + V/X: nothing else looks so
                yield _cut(m, text, "ID_NUMBER", sub, 0.97, "nic_old", *why)
                continue
            says = names_it("nic", ("document", "account"), t, m.start(), m.end())
            if says is False:
                continue
            if says:
                yield _cut(m, text, "ID_NUMBER", sub, 0.97, "nic_new", *why, "identity-card word nearby")
            else:
                yield _cut(m, text, "ID_NUMBER", sub, 0.75, "nic_new", *why)


def _phone(t: str, text: str):
    def kind(nsn: str) -> tuple[str, str] | None:
        if nsn[:2] in MOBILE_PREFIXES:
            return "MOBILE", "Sri Lankan mobile prefix 0" + nsn[:2]
        if nsn[:2] in AREA_CODES and nsn[2] != "0":
            return "LANDLINE", f"area code 0{nsn[:2]} ({AREA_CODES[nsn[:2]]})"
        return None

    def tidy(s: str) -> bool:                # real numbers use few separators: "077 123 4567"
        return len(re.findall(r"[ .-]", s)) <= 4 and not re.match(r"\d{1,2}[-.]\d{1,2}[-.](?:19|20)\d\d\b", s)

    for m in PHONE_INTL.finditer(t):
        k = kind(_digits(m.group(1)))
        if k and tidy(m.group(1)):
            yield _cut(m, text, "PHONE", k[0], 0.98, "phone_intl", "country code +94", k[1])
    for m in PHONE_LOCAL.finditer(t):
        nsn = _digits(m.group())[1:]
        k = kind(nsn)
        if not k or not tidy(m.group()):
            continue
        says = names_it("phone", ("document", "account"), t, m.start(), m.end(), reach=18)
        if says is False:
            continue
        yield _cut(m, text, "PHONE", k[0], 0.95 if says else 0.85, "phone_local", k[1],
                   *(["phone word nearby"] if says else []))
    for m in PHONE_BARE.finditer(t):         # no leading 0 or +: only with a phone word close by
        k = kind(_digits(m.group(1) or m.group(2)))
        if k and names_it("phone", ("document", "account"), t, m.start(), m.end()) \
                and distance("phone", t, m.start(), m.end()) <= 30:
            yield _cut(m, text, "PHONE", k[0], 0.8, "phone_bare", k[1], "phone word nearby")
    for m in PHONE_FOREIGN.finditer(t):
        if 8 <= len(_digits(m.group())) <= 15:
            yield _cut(m, text, "PHONE", None, 0.8, "phone_foreign", "international number starting with +")


def _email(t: str, text: str):
    for m in EMAIL.finditer(t):
        if ".." in m.group():
            continue
        end = m.end()
        glued = _GLUED_TLD.search(m.group())
        if glued:                             # ".lkla" -> ".lk": the ending is not part of the address
            end = m.start() + glued.end(1)
        yield Detection(m.start(), end, "EMAIL", None, text[m.start():end], 0.99, "email", ("valid email format",))


def _card(t: str, text: str):
    for m in CARD.finditer(t):
        n = _digits(m.group())
        net = card_network(n)
        if net and len(set(n)) > 2 and luhn_valid(n):
            # 1 in 10 random numbers passes Luhn: an ungrouped number called an account is an account
            if m.group().isdigit() and names_it("card", ("account", "document"), t, m.start(), m.end()) is False:
                continue
            yield _cut(m, text, "CREDIT_CARD", "NUMBER", 0.97, "card", f"{net} number range", "Luhn check digit is correct")
    for m in CVV.finditer(t):
        before = re.search(r"([^\d\n]{1,40})$", t[:m.start()][-40:])
        after = re.match(r"[ (-]{1,2}([^\d\n.,;]{0,14})", t[m.end():])   # "544 kiyana CVV eka"
        if (before and CUES["cvv"].search(before.group(1))) or (after and CUES["cvv"].search(after.group(1))):
            yield _cut(m, text, "CREDIT_CARD", "CVV", 0.85, "cvv", "3-4 digits next to a card security code word")


def _ip(t: str, text: str):
    for pattern, ver in ((IPV4, 4), (IPV6, 6)):
        for m in pattern.finditer(t):
            try:
                ip = ipaddress.ip_address(m.group())
            except ValueError:
                continue
            if ip.is_unspecified or str(ip).startswith("255.") or any(ip in net for net in PRIVATE_NETS) or str(ip) in ("127.0.0.1", "::1"):
                continue
            d = distance("version", t, m.start(), m.end(), left_only=True)
            if ver == 4 and d is not None and d <= 3:        # "version 1.2.3.4"
                continue
            yield _cut(m, text, "IP_ADDRESS", None, 0.95, f"ipv{ver}", f"valid IPv{ver} address")


def _vehicle(t: str, text: str):
    def plate(m, score, rule, *why):
        return _cut(m, text, "VEHICLE_NUMBER", "PLATE", score, rule, *why)

    for m in PLATE_PROVINCE.finditer(t):
        yield plate(m, 0.95, "plate_province", f"province code {m.group()[:2]} + series + 4 digits")
    for m in PLATE_SRI.finditer(t):
        yield plate(m, 0.95, "plate_sri", "old 'Sri' number plate format")
    chassis = []
    for pattern, rule in ((VIN, "chassis_vin"), (FRAME, "chassis_frame")):
        for m in pattern.finditer(t):
            says = names_it("chassis", ("account",), t, m.start(), m.end())
            if says is False:
                continue
            chassis.append(m.span())
            yield _cut(m, text, "VEHICLE_NUMBER", "CHASSIS", 0.9 if says else 0.75, rule, "chassis / VIN format",
                       *(["vehicle word nearby"] if says else []))
    # "CAB-1234" and "19-1234" also fit codes, years and house numbers: the context must say vehicle,
    # with a vehicle word or a chassis number in the same line (a table row)
    for pattern, rule, score in ((PLATE_SERIES, "plate_series", 0.85), (PLATE_NUMERIC, "plate_numeric", 0.8)):
        for m in pattern.finditer(t):
            if rule == "plate_series" and re.match(r"[A-Z]+", m.group()).group() in NOT_SERIES:
                continue
            says = names_it("plate", ("document", "account", "phone", "cvv"), t, m.start(), m.end())
            by_row = any(min(abs(m.start() - b), abs(a - m.end())) <= 60
                         and "\n" not in t[min(b, m.end()):max(a, m.start())] for a, b in chassis)
            if says or (says is None and by_row):
                yield plate(m, score, rule, "number plate format",
                            "vehicle word nearby" if says else "chassis number in the same row")


def detect(text: str) -> list[Detection]:
    """All L1 detections in `text`, in order, never overlapping (highest score wins, then the longest)."""
    t = text.translate(_NORMAL)
    found = [d for rule in (_email, _card, _nic, _phone, _ip, _vehicle) for d in rule(t, text)]
    urls = [m.span() for m in URL.finditer(t)]
    found = [d for d in found if d.label in ("EMAIL", "IP_ADDRESS")
             or not any(a <= d.start and d.end <= b for a, b in urls)]
    found.sort(key=lambda d: (-d.score, -(d.end - d.start), d.start))
    kept: list[Detection] = []
    for d in found:
        if all(d.end <= k.start or d.start >= k.end for k in kept):
            kept.append(d)
    return sorted(kept, key=lambda d: d.start)


def mask(text: str, detections: list[Detection] | None = None) -> str:
    """`text` with each detection replaced by [LABEL] ([NIC] for NIC numbers)."""
    out, pos = [], 0
    for d in detections if detections is not None else detect(text):
        name = "NIC" if (d.subtype or "").startswith("NIC_") else d.label
        out += [text[pos:d.start], f"[{name}]"]
        pos = d.end
    return "".join(out) + text[pos:]


if __name__ == "__main__":
    source = " ".join(sys.argv[1:]) or sys.stdin.read()
    for det in detect(source):
        print(f"{det.label}/{det.subtype}  {det.value!r}  score {det.score}  ({'; '.join(det.reasons)})")
    print(mask(source))
