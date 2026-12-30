"""L1: the regex engine. Finds PII that has a checkable format, and says why.

    from src.detect.regex_engine import detect
    for d in detect("NIC 199512345678, call 077 123 4567"):
        print(d.label, d.subtype, d.value, d.score, d.reasons)

    python -m src.detect.regex_engine "NIC 199512345678, call 077 123 4567"

Each rule has three steps: a pattern proposes candidates, a validator checks what a pattern cannot (NIC day
code, Luhn, number plan, octet range), and context words (cues.py) set the score. When a candidate is
rejected the search goes on inside it, so "OTP 0123 077 123 4567" still finds the phone number.

Scores are hand-set bands, not probabilities:
  >= 0.9     the format is distinctive, or a word nearby supports it
  0.5 - 0.9  the format fits and the context says little
  < 0.5      a word names the number as something else ("order number 077...")
`detect` returns >= 0.5 by default; the span merger should ask for min_score=0 and let XLM-R decide the rest.

Finds: ID_NUMBER (NIC_OLD, NIC_NEW), PHONE, EMAIL, IP_ADDRESS, CREDIT_CARD (NUMBER, CVV),
VEHICLE_NUMBER (PLATE, CHASSIS), and since 2.1 simple passwords (letters and digits) named by a password word. A password has
no format, so this rule needs the word: "my password is kamal123". Labels and subtypes are those of docs/DATA_FORMAT.md.

Offsets are code points into the text as given. `\\b` is not used: Sinhala and Tamil letters are word
characters to Python, so `\\b` fails on "0771234567ට" where an ending is attached to the number.
Standard library only.
"""

from __future__ import annotations

import ipaddress
import re
import sys
from bisect import bisect_left, insort
from calendar import isleap
from dataclasses import dataclass, field, replace
from datetime import date

from ..sl_gen.card import luhn_valid
from ..sl_gen.nic import decode
from ..sl_gen.phone import AREA_CODES, MOBILE_PREFIXES
from .cues import _WORD, CUES, follows, named, near

ENGINE_VERSION = "2.1"
CONFIRMED, POSSIBLE, DOUBTFUL = 0.95, 0.75, 0.4
DEFAULT_MIN_SCORE = 0.5


@dataclass(frozen=True)
class Detection:
    start: int
    end: int
    label: str
    subtype: str | None
    value: str
    score: float
    rule: str
    reasons: tuple[str, ...] = field(default=())
    decoded: str | None = None      # what a NIC reveals. Personal data: show it to its owner, never log it
    layer: str = "L1"

    def to_dict(self, personal: bool = False) -> dict:
        """`value` and `decoded` are left out unless personal=True, so the default is safe to log."""
        d = {"start": self.start, "end": self.end, "label": self.label, "subtype": self.subtype,
             "score": self.score, "rule": self.rule, "reasons": list(self.reasons), "layer": self.layer}
        return {**d, "value": self.value, "decoded": self.decoded} if personal else d


# ------------------------------------------------------------ normalising

# One-to-one replacements: odd spaces, dashes, full-width characters, Sinhala and Tamil digits.
_NORMAL = {c: " " for c in (0x09, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000)}
_NORMAL |= {c: "-" for c in (*range(0x2010, 0x2016), 0x2212, 0xFE58, 0xFE63)}
_NORMAL |= {0xFF01 + i: chr(0x21 + i) for i in range(94)}
_NORMAL |= {base + i: str(i) for base in (0x0BE6, 0x0DE6) for i in range(10)}
# Invisible characters. Joiners go only between ASCII characters: Sinhala needs them ("Sri" = ශ + ් + ZWJ + රී).
_INVISIBLE = re.compile("[​⁠﻿­‎‏]|(?<=[\x20-\x7e])[‌‍]+(?=[\x20-\x7e])")


def _normalise(text: str) -> tuple[str, list[int] | None]:
    """(clean text, original index of each character; None if nothing was removed)."""
    t = text.translate(_NORMAL)
    gone = {i for m in _INVISIBLE.finditer(t) for i in range(*m.span())}
    if not gone:
        return t, None
    index = [i for i in range(len(t)) if i not in gone]
    return "".join(t[i] for i in index), index


# ------------------------------------------------------------ patterns

# Romanised Sinhala/Tamil case endings people glue onto a value: "kamal@example.lkla", "10.1.2.3ku"
ENDINGS = r"(?:a|la|il|ku|kku|in|oda|ai|lerundhu|irundhu|nu|ta|ge|eka|ekata|eken|ekema|eke|yi|da)"
A = r"(?<![A-Za-z0-9])"                                     # start: not inside a Latin word or number
Z = rf"(?:(?![A-Za-z0-9])|(?={ENDINGS}(?![A-Za-z0-9])))"    # end: the same, or a romanised ending
NUM_A = r"(?<![A-Za-z0-9])(?<![0-9][-.])"                   # number: not the tail of a decimal, date or code
# any word may be glued on ("0771234567udan"), but not code ("...abcdef", "...a1")
GLUE = r"(?![A-Za-z]{1,12}[0-9])(?![A-Fa-f]{3,40}(?![A-Za-z]))"
NUM_Z = r"(?![0-9])(?![-.][0-9])" + GLUE

EMAIL = re.compile(r"(?<![A-Za-z0-9_%+-])(?<![A-Za-z0-9]\.)[A-Za-z0-9_](?:[A-Za-z0-9._%+'-]{0,120}[A-Za-z0-9_+-])?"
                   r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}")
TLDS = r"(?:com|org|net|edu|gov|info|biz|io|lk|in|uk|us|au|co)"
# what may be stuck to a known top-level domain: an ending (".lkla") or the next sentence (".com.Please")
_GLUED = re.compile(rf"\.{TLDS}(?=(?:{ENDINGS}|\.?[A-Z][a-z]*)$)|\.(?i:{TLDS})(?=(?:ta|la|ku|ge|eka|ekata)$)")
_URL_LOGIN = re.compile(r"://[^\s/@]{0,64}:$")                 # postgres://user:password@host
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
# what comes before a personal value in a link, as opposed to a page or product number
_URL_VALUE = re.compile(r"(?:=|%2B|wa\.me/|(?:call|send|tel|phone|nic)[/:])\+?$", re.I)

_S1, _S0 = r"[ ./-]{1,3}", r"[ ./-]{0,3}"
_D = "[0-9]"
_SEVEN = (rf"(?:{_D}{{7}}|{_D}{{3}}{_S1}{_D}{{4}}|{_D}{{4}}{_S1}{_D}{{3}}|{_D}{{3}}{_S1}{_D}{{2}}{_S1}{_D}{{2}}"
          rf"|{_D}{{2}}{_S1}{_D}{{2}}{_S1}{_D}{{3}}|{_D}{{2}}{_S1}{_D}{{5}}|{_D}{_S0}{_D}{{3}}{_S1}{_D}{{3}}|{_D}{_S1}{_D}{{6}})")
# a phone may follow its label directly ("Tel0771234567") or another full number ("0771234567-0712345678")
PHONE_A = (r"(?:(?<![A-Za-z0-9])(?<![0-9][-.])|(?<=[0-9]{10}[-.])|(?<=[Tt][Ee][Ll])|(?<=[Pp]hone)|(?<=[Mm]obile)"
           r"|(?<=%2[Bb]))")
PHONE_Z = r"(?![0-9])(?![-.](?!0[0-9]{9}(?![0-9])|\+94)[0-9])" + GLUE
PHONE_INTL = re.compile(rf"(?:(?<![A-Za-z0-9+])|(?<=tel:))(?:\(\+?94\)|\+ ?94|0094){_S0}(?:\(0\)|0(?=[ (]?{_D}{{2}}))?{_S0}"
                        rf"(?P<nsn>(?:\({_D}{{2}}\)|{_D}{{2}}){_S0}{_SEVEN})" + PHONE_Z)
PHONE_LOCAL = re.compile(PHONE_A + rf"(?:\(0(?P<a>{_D}{{2}})\){_S0}(?P<b>{_SEVEN})|0(?P<nsn>{_D}{{2}}{_S0}{_SEVEN}))" + PHONE_Z)
PHONE_94 = re.compile(PHONE_A + rf"94[ -]?(?P<nsn>7{_D}[ -]?{_SEVEN})" + PHONE_Z)
PHONE_BARE = re.compile(PHONE_A + rf"(?P<nsn>7{_D}[ -]?{_D}{{3}}[ -]?{_D}{{4}})" + PHONE_Z)
PHONE_FOREIGN = re.compile(rf"(?<![A-Za-z0-9+])(?:\+|00)(?!94)(?=[1-9]){_D}{{1,3}}[ .-]?(?:\({_D}{{1,4}}\)[ .-]?)?{_D}{{2,12}}"
                           rf"(?:[ .-]{_D}{{2,7}}){{0,4}}" + NUM_Z)

_NIC_A = r"(?:(?<![A-Za-z0-9])(?<![0-9][-.])|(?<=[Nn][Ii][Cc]))"
NIC_OLD = re.compile(_NIC_A + r"[0-9](?:[ -]?[0-9]){8}[ -]?[VvXx]" + Z)
NIC_NEW = re.compile(_NIC_A + r"(?:[0-9]{12}|[0-9]{4}([ -])[0-9]{4}\1[0-9]{4}|[0-9]{4}[ -][0-9]{3}[ -][0-9]{4}[ -]?[0-9]"
                     r"|[0-9]{4}[ -][0-9]{8}|[0-9]{8}[ -][0-9]{4}|[0-9]{7}[ -][0-9]{5}|[0-9]{7}[ -][0-9]{4}[ -][0-9])" + NUM_Z)
_NIC_USUAL = re.compile(r"[0-9]{12}|[0-9]{4}([ -])[0-9]{4}\1[0-9]{4}")

DIGIT_RUN = re.compile(NUM_A + r"[0-9]+(?:[ -][0-9]+)*(?![0-9])")
CARD_SHAPES = {(4, 4, 4, 4, 3), (4, 4, 4, 4), (4, 6, 5), (4, 6, 4)}
CVV = re.compile(r"(?<![A-Za-z0-9])(?<![0-9][/.,:-])[0-9]{3,4}" + Z + r"(?![-/.,:][0-9])")
_CVV_FIRST = re.compile(r"(?<![A-Za-z0-9])(?<![0-9][/.,:-])([0-9]{3,4})[ (-]{1,2}[^0-9\n.,;]{0,14}$")   # "544 kiyana CVV"
_MONEY = re.compile(r" ?(?:rupees|rs|lkr|usd|%|රු|ரூ)", re.I)

IPV4 = re.compile(r"(?<![A-Za-z0-9.])[0-9]{1,3}(?:\.[0-9]{1,3}){3}" + Z + r"(?!\.[0-9])")
IPV6 = re.compile(r"(?<![A-Za-z0-9:.])(?:[0-9A-Fa-f]{0,4}:){2,7}(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[0-9A-Fa-f]{0,4})"
                  rf"(?:(?![A-Za-z0-9:])|(?={ENDINGS}(?![A-Za-z0-9])))(?!\.[0-9])")
# addresses that every home or office reuses, and netmasks: they identify nobody
LOCAL_NETS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
                                                "127.0.0.0/24", "255.0.0.0/8", "::1/128", "fe80::/10")]

PLATE_PROVINCE = re.compile(A + r"(?i:(?:WP|CP|SP|NP|EP|NW|NC|UP|SG)[ -]{1,3}(?P<series>[A-Z]{2,3})(?P<sep>[ -]{0,3})[0-9]{4})" + Z)
PLATE_SERIES = re.compile(r"(?<![A-Za-z0-9-])(?P<series>[A-Za-z]{2,3})(?P<sep>[ -]?)(?P<n>[0-9]{4})" + Z + r"(?!-[0-9])")
PLATE_NUMERIC = re.compile(r"(?<![A-Za-z0-9/.:,-])(?P<p>[0-9]{1,3})(?P<sep>[ -])(?P<n>[0-9]{4})" + Z + r"(?![-/.:][0-9])")
PLATE_SRI = re.compile(NUM_A + r"[0-9]{1,2} ?(?:ශ්‍?රී|SRI|Sri) ?[0-9]{4}" + Z)
# 2-3 letters + 4 digits that are not plates: codes, currencies, months and car makes before a year, ordinary words
NOT_SERIES = set("CVV CVC CID PIN OTP NIC TIN VAT ISO LOT SKU REF INV PO ID NO RS LKR USD EUR GBP INR JAN FEB MAR APR "
                 "MAY JUN JUL AUG SEP OCT NOV DEC GMT UTC AND THE TO IN OF OR AT ON BY IS AS FOR ALL NEW LED TV EXT TEL "
                 "FAX BMW KIA VW EV SUV MG GTR BYD GMC AMG DOB AGE QTY ROW COL FY CE".split())
VIN = re.compile(A + r"(?=[A-Z0-9]{0,16}[0-9])(?=[A-Z0-9]{0,16}[A-Z])[A-HJ-NPR-Z0-9]{17}" + Z)
FRAME = re.compile(A + r"(?:[A-Z]{3}-)?(?=[A-Z0-9]{0,5}[0-9])(?P<stem>[A-Z]{1,4})[A-Z0-9]{1,5}-[0-9]{6,7}" + Z)


def _scan(pattern: re.Pattern[str], t: str, accept):
    """Detections accepted by `accept(match)`. After a rejected match the search resumes one character later."""
    pos = 0
    while m := pattern.search(t, pos):
        d = accept(m)
        if d:
            yield d
        pos = max(d.end, m.start() + 1) if d else m.start() + 1


def _digits(s: str) -> str:
    return re.sub(r"[^0-9]", "", s)


def _hit(t: str, span: tuple[int, int], label: str, subtype: str | None, score: float, rule: str, *why: str,
         decoded: str | None = None) -> Detection:
    return Detection(*span, label, subtype, t[slice(*span)], score, rule, tuple(w for w in why if w), decoded)


_BUT = {"document": "but the words before it suggest an order, invoice or product number",
        "account": "but the words before it suggest an account number",
        "version": "but the words before it suggest a version or section number",
        "longer": "but it is part of a longer number"}
_NEARBY = {"nic": "identity-card word nearby", "phone": "phone word nearby", "chassis": "vehicle word nearby"}


def _judge(kind: str, t: str, span: tuple[int, int], reach: int = 60,
           against: tuple[str, ...] = ("document", "account")) -> tuple[float, str]:
    """(score band, reason) from the words around a candidate."""
    other = named(against, t, span[0])
    if other and kind != "phone" and follows(kind, t, span[1]):      # "shipment X, vehicle id number"
        other = None
    if other:
        return DOUBTFUL, _BUT[other]
    if near(kind, t, *span, reach):
        return CONFIRMED, _NEARBY[kind]
    return POSSIBLE, ""


# ------------------------------------------------------------ rules

def _email(t: str):
    for m in EMAIL.finditer(t):
        if _URL_LOGIN.search(t, max(0, m.start() - 80), m.start()):
            continue
        glued = _GLUED.search(m.group())
        end = m.start() + glued.end() if glued else m.end()
        yield _hit(t, (m.start(), end), "EMAIL", None, 0.99, "email", "matches the email format")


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


def _card(t: str):
    def at(part):
        """The card made of these digit groups, or None."""
        shape = tuple(b - a for a, b in part)
        if not (shape in CARD_SHAPES or len(part) == 1 and 13 <= shape[0] <= 19):
            return None
        span = part[0][0], part[-1][1]
        number = _digits(t[slice(*span)])
        net = card_network(number)
        if not net or len(set(number)) < 2 or not luhn_valid(number):
            return None
        why = [f"{net} number range", "the check digit is correct"]
        # 1 in 10 random numbers passes Luhn: an ungrouped number called an account is doubtful
        other = len(part) == 1 and not near("card", t, *span) and named(("account", "document"), t, span[0])
        return _hit(t, span, "CREDIT_CARD", "NUMBER", DOUBTFUL if other else 0.97, "card", *why, _BUT[other] if other else "")

    for run in DIGIT_RUN.finditer(t):
        groups = [g.span() for g in re.compile("[0-9]+").finditer(t, *run.span())]
        i = 0
        while i < len(groups):
            # longest shape first: 19 digits, then 16 (what follows may be a CVV or an expiry date)
            size, d = next(((n, d) for n in (5, 4, 3, 1) if len(groups) - i >= n and (d := at(groups[i:i + n]))), (1, None))
            if d:
                yield d
            i += size


def _cvv(t: str):
    why = "3-4 digits next to a card security code word"
    for cue in CUES["cvv"].finditer(t):
        m = CVV.search(t, cue.end(), cue.end() + 48)
        if m:
            between = t[cue.end():m.start()]
            close = len(between) <= 4 or named(("cvv",), t, m.start()) is not None
            year = m.end() - m.start() == 4 and m.group()[:2] in ("19", "20")
            if len(between) <= 40 and not re.search(r"[0-9\n]|[.!?]\s", between) and (close or not year) \
                    and not _MONEY.match(t, m.end()):
                yield _hit(t, m.span(), "CREDIT_CARD", "CVV", 0.95 if close else 0.85, "cvv", why)
                continue
        low = max(0, cue.start() - 24)                  # the number may come first
        first = _CVV_FIRST.search(t[low:cue.start()])
        if first and not (first.start(1) == 0 and low and re.match(r"[A-Za-z0-9.,:/-]", t[low - 1])):
            yield _hit(t, (low + first.start(1), low + first.end(1)), "CREDIT_CARD", "CVV", 0.85, "cvv", why)


def _nic(t: str):
    def decoded(m):
        try:
            d = decode(re.sub(r"[ -]", "", m.group()))
        except ValueError:
            return None
        if not 1900 <= d["year"] <= date.today().year - 15:          # a NIC is issued from age 15
            return None
        # the day code for 29 Feb in a year without one: still NIC-shaped, but the date cannot be trusted
        real = (d["month"], d["day"]) != (2, 29) or isleap(d["year"])
        says = f"birth date {d['year']}-{d['month']:02d}-{d['day']:02d}, sex {'female' if d['female'] else 'male'}"
        return (f"matches the {d['format']} NIC format", "a NIC reveals its holder's birth date and sex"), says if real else None

    def old(m):
        s, info = m.group(), decoded(m)
        seps = len(re.findall("[ -]", s))
        if not info or seps > 1 and not near("nic", t, *m.span()) and (s[-1] in "xX" or seps > 4):
            return None
        if s[-1] in "xX" and s[-2] == " " and re.match(" *[0-9]", t[m.end():m.end() + 3]):
            return None                                              # "921234567 x 3"
        return _hit(t, m.span(), "ID_NUMBER", "NIC_OLD", 0.97, "nic_old", *info[0], decoded=info[1])

    def new(m):
        s, info = m.group(), decoded(m)
        if not info:
            return None
        score, why = _judge("nic", t, m.span())
        if score != CONFIRMED and not _NIC_USUAL.fullmatch(s):
            return None
        # four more digits before or after in the same style: part of a longer number, such as a card
        if len(s) > 12 and (re.search(r"[0-9]{4}[ -]$", t[max(0, m.start() - 5):m.start()])
                            or re.match(r"[ -][0-9]{4}(?![0-9])", t[m.end():m.end() + 6])):
            score, why = DOUBTFUL, _BUT["longer"]
        return _hit(t, m.span(), "ID_NUMBER", "NIC_NEW", score, "nic_new", *info[0], why, decoded=info[1])

    yield from _scan(NIC_OLD, t, old)
    yield from _scan(NIC_NEW, t, new)


def _phone(t: str):
    def kind(nsn: str) -> tuple[str, str] | None:
        if nsn[:2] in MOBILE_PREFIXES:
            return "MOBILE", "Sri Lankan mobile prefix 0" + nsn[:2]
        if nsn[:2] in AREA_CODES and nsn[2] != "0":
            return "LANDLINE", f"area code 0{nsn[:2]} ({AREA_CODES[nsn[:2]]})"
        return None

    def intl(m):
        k = kind(_digits(m["nsn"]))
        return k and _hit(t, m.span(), "PHONE", k[0], 0.98, "phone_intl", "country code +94", k[1])

    def local(m):
        k = kind(_digits(m["nsn"] or m["a"] + m["b"]))
        if not k:
            return None
        score, why = _judge("phone", t, m.span())
        if score == POSSIBLE:
            score = 0.85
            if " " in m.group() and re.match(r" [1-9][0-9]{3}(?![0-9])", t[m.end():m.end() + 6]):
                # "0112 077 123 4567": a whole phone number starts inside this one
                inner = (PHONE_LOCAL.match(t, i) for i in range(m.start() + 1, m.end()) if t[i] == "0")
                if any(n and kind(_digits(n.group())[1:]) for n in inner):
                    return None
                score, why = DOUBTFUL, _BUT["longer"]
        return _hit(t, m.span(), "PHONE", k[0], score, "phone_local", k[1], why)

    def no_zero(m):
        """"94771234567" and "771234567": without 0 or + a phone word or a phone link must support them."""
        k = kind(_digits(m["nsn"]))
        if not k:
            return None
        score, why = _judge("phone", t, m.span(), reach=30)
        if score != CONFIRMED:
            if not _URL_VALUE.search(t, max(0, m.start() - 12), m.start()):
                return None
            why = "written as a value in a link"
        return _hit(t, m.span(), "PHONE", k[0], 0.9, "phone_no_zero", k[1], why)

    def foreign(m):
        n = _digits(m.group())
        zeros = m.group()[0] == "0"
        n = n[2:] if zeros else n
        sure = near("phone", t, *m.span(), 40)
        if not 9 <= len(n) <= 15 or n[0] == "1" and (len(n) != 11 or n[1] in "01") or zeros and (not sure or named(("document", "account"), t, m.start())):
            return None
        return _hit(t, m.span(), "PHONE", None, CONFIRMED if sure else 0.8, "phone_foreign",
                    "international number with a country code", _NEARBY["phone"] if sure else "")

    yield from _scan(PHONE_INTL, t, intl)
    yield from _scan(PHONE_LOCAL, t, local)
    yield from _scan(PHONE_94, t, no_zero)
    yield from _scan(PHONE_BARE, t, no_zero)
    yield from _scan(PHONE_FOREIGN, t, foreign)


def _ip(t: str):
    def accept(m):
        s = m.group()
        try:
            ip = ipaddress.ip_address(s)
        except ValueError:
            return None
        real = getattr(ip, "ipv4_mapped", None) or ip                # ::ffff:203.0.113.9
        if ip.is_unspecified or any(real in n for n in LOCAL_NETS if n.version == real.version):
            return None
        why = f"matches the IPv{ip.version} address format"
        if ip.version == 4 and named(("version",), t, m.start()):
            return _hit(t, m.span(), "IP_ADDRESS", None, DOUBTFUL, "ipv4", why, _BUT["version"])
        # "a::b" and "face::add" are code: a short address needs three groups or a network word
        if ip.version == 6 and real is ip and sum(bool(g) for g in s.split(":")) < 3 and not near("ip", t, *m.span(), 12):
            return None
        return _hit(t, m.span(), "IP_ADDRESS", None, 0.95, f"ipv{ip.version}", why)

    yield from _scan(IPV6, t, accept)
    yield from _scan(IPV4, t, accept)


def _vehicle(t: str):
    def plate(m, score, rule, *why):
        return _hit(t, m.span(), "VEHICLE_NUMBER", "PLATE", score, rule, *why)

    def province(m):
        s, dash = m.group(), "-" in m["sep"]
        if m["series"].upper() in NOT_SERIES and not dash:
            return None                                              # "UP TO 2024"
        if s.upper() != s and not (dash and near("plate", t, *m.span())):
            return None
        return plate(m, 0.95, "plate_province", f"province code {s[:2].upper()} + series + 4 digits")

    chassis: list[tuple[int, int]] = []

    def frame(m):
        stem = m.groupdict().get("stem")
        if stem in NOT_SERIES or not stem and re.fullmatch("[A-F0-9]+", m.group()):     # a hash, not a VIN
            return None
        # a VIN is distinctive: "shipment <VIN>" is common in freight papers
        score, why = _judge("chassis", t, m.span(), against=("document", "account") if stem else ("account",))
        if score > DOUBTFUL:
            chassis.append(m.span())
        return _hit(t, m.span(), "VEHICLE_NUMBER", "CHASSIS", min(score, 0.9), "chassis_frame" if stem else "chassis_vin",
                    "chassis / VIN format", why)

    def same_row(m):
        """A chassis number within 60 characters on the same line (a table row)."""
        i = bisect_left(chassis, m.span())
        return any(min(abs(m.start() - b), abs(a - m.end())) <= 60 and "\n" not in t[min(b, m.end()):max(a, m.start())]
                   for a, b in chassis[max(0, i - 1):i + 1])

    def weak(m):
        """"CAB-1234" and "19-1234" also fit codes, years and house numbers: the context must say vehicle."""
        series, dash = m.groupdict().get("series"), m["sep"] == "-"
        year = m["n"][:2] in ("19", "20")
        direct = named(("plate",), t, m.start()) or follows("plate_word", t, m.end(), 22)
        if series and (series.upper() in NOT_SERIES and not (dash and direct) or not series.isupper() and not dash):
            return None
        if not direct:
            if named(("document", "account", "phone", "cvv", "card"), t, m.start()):
                return None
            if same_row(m):
                return plate(m, 0.8, "plate_row", "number plate format", "chassis number in the same row")
            # "bus at 10 2024", "registered 12-2024"
            if not series and not dash or year and (not dash or not series and int(m["p"]) <= 12):
                return None
        if not near("plate", t, *m.span()):
            return None
        return plate(m, 0.85 if series else 0.8, "plate_series" if series else "plate_numeric", "number plate format",
                     "vehicle word nearby")

    yield from _scan(PLATE_PROVINCE, t, province)
    yield from _scan(PLATE_SRI, t, lambda m: plate(m, 0.95, "plate_sri", "old 'Sri' number plate format"))
    yield from _scan(VIN, t, frame)
    yield from _scan(FRAME, t, frame)
    chassis.sort()
    yield from _scan(PLATE_SERIES, t, weak)
    yield from _scan(PLATE_NUMERIC, t, weak)


# What may stand between a password word and the password: "password eka thamai:". A line break only after a colon.
_PW_LINK = re.compile(rf"[{_WORD}]*(?P<link>(?:[ \t:=*\"'`([>|-]|(?<=[:*])\n|(?<![A-Za-z{_WORD}])(?:is|now|still|to|eka|ekak|thamai|tamai|wenne|vandhu|vanthu"
                      rf"|එක|එකක්|තමයි|වන|වන්නේ|වෙන්නේ|என்பது|வந்து|ஆன)(?![A-Za-z{_WORD}])){{1,12}})", re.I)
# After the value only closing marks and then a space, or a Sinhala or Tamil ending: half of "PY65Hm!YpQ" must not pass for a password
_PW_VALUE = re.compile(r"(?=[A-Za-z_]*[0-9])[A-Za-z0-9_]{4,64}(?=[.,;:!?]?[\"'`*)\]}|]*[.,;:!?]?(?:\s|$|</|\\n|[" + _WORD + "]))")
_PW_NEW = re.compile(r"(?i)(?<![a-z])(?:chang|set|reset|updat)[a-z]*(?![a-z])[^.!?\n]{0,30}$")


def _password(t: str):
    """Passwords of letters and digits. Those with symbols are left to XLM-R, which was trained on them. One of letters only cannot be
    told from the next word: "my password is wrong"."""
    for cue in CUES["password"].finditer(t):
        link = _PW_LINK.match(t, cue.end())
        m = link and _PW_VALUE.match(t, link.end())
        if not m or cue.group() == "PW" and re.fullmatch("[ -]", link["link"]):                 # "PW-9812" is a number plate
            continue
        said = re.search(r"[:=]|(?<![a-z])is(?![a-z])", link["link"], re.I)
        if re.fullmatch(r"(?:19|20)[0-9]{2}", m.group()) and not said:                       # "password 2024 di change kala"
            continue
        if re.search(r"(?<![a-z])to(?![a-z])", link["link"], re.I) and not _PW_NEW.search(t, max(0, cue.start() - 50), cue.start()):
            continue                                                                         # "send the password to 0771234567"
        yield _hit(t, m.span(), "PASSWORD", None, 0.95, "password", "password word nearby")


# ------------------------------------------------------------ public functions

RULES = (_password, _email, _card, _cvv, _nic, _phone, _ip, _vehicle)


def detect(text: str, min_score: float = DEFAULT_MIN_SCORE) -> list[Detection]:
    """L1 detections with at least `min_score`, in order, never overlapping (highest score wins, then the longest)."""
    t, index = _normalise(text)
    urls = [m.span() for m in URL.finditer(t)]
    found = [d for rule in RULES for d in rule(t) if d.score >= min_score and not _in_address(d, t, urls)]
    found.sort(key=lambda d: (-d.score, d.start - d.end, d.start))
    kept: list[tuple[int, int, int]] = []                # (start, end, position in `found`): sorted, disjoint
    for n, d in enumerate(found):
        i = bisect_left(kept, (d.start, d.end, n))
        if (i == 0 or kept[i - 1][1] <= d.start) and (i == len(kept) or d.end <= kept[i][0]):
            insort(kept, (d.start, d.end, n))
    out = []
    for a, b, n in kept:
        if index is not None:
            a, b = index[a], index[b - 1] + 1
        out.append(replace(found[n], start=a, end=b, value=text[a:b]))
    return out


def _in_address(d: Detection, t: str, urls: list[tuple[int, int]]) -> bool:
    """Digits in a web address are usually page or product numbers; a value after "=" or "wa.me/" is kept."""
    if not urls or d.label in ("EMAIL", "IP_ADDRESS"):
        return False
    i = bisect_left(urls, (d.start + 1, 0)) - 1
    return i >= 0 and d.start < urls[i][1] and not _URL_VALUE.search(t, max(urls[i][0], d.start - 12), d.start)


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
    for det in detect(source, 0):
        print(f"{det.label}/{det.subtype}  {det.value!r}  score {det.score}  ({'; '.join(det.reasons)})"
              + (f"  [{det.decoded}]" if det.decoded else ""))
    print(mask(source))
