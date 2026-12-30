"""Join L1 (regex) and L2 (XLM-R) into one list of detections.

    from src.detect.merge import Detector
    detector = Detector.load("data/models/xlmr_b3")
    for d in detector("mage nama Kamal, call 0774829163"):
        print(d.label, d.value, d.layer, d.reasons)

    python -m src.detect.merge data/models/xlmr_b3 "mage nama Kamal, call 0774829163"

Regex knows formats, XLM-R knows context, so each type is decided by the layer that can know:

  EMAIL, CREDIT_CARD, VEHICLE_NUMBER   regex decides (XLM-R is not trained on the last two)
  NIC, PHONE       regex finds the number. With a supporting word (score >= 0.9) it is accepted; without one XLM-R must
                   agree, because invoice and tracking numbers have the same shape
  IP_ADDRESS       both must agree: a version number has the same shape. XLM-R alone also counts, if it is sure
  BANK_ACCOUNT     XLM-R only. It must be very sure unless a word such as "account" is near: receipt and payment
                   numbers have the same shape
  PASSWORD         XLM-R, and since 1.1 regex for simple ones after a password word, because XLM-R only saw passwords with symbols in
                   training. Where XLM-R finds a password that holds the simple one, XLM-R's edges count. A lower score is enough when a word such as "password" is near: a missed password is the
                   worst mistake, and the model is less sure of simple ones like a name with digits
  other types      XLM-R above a score limit

An XLM-R answer of NIC, PHONE or EMAIL where regex finds no valid format is dropped. Numbers take the edges of the regex
match. Without a model the regex layer works alone. The limits were chosen on validate (src/detect/evaluate_merge.py).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, replace

from .cues import near
from .regex_engine import Detection, detect

MERGE_VERSION = "1.1"
FORMAT_TYPES = ("NIC", "PHONE", "EMAIL")                 # never accepted from XLM-R alone
NAMES = {"PERSON": "a person's name", "ADDRESS": "an address", "LOCATION": "a place", "DOB": "a date of birth",
         "ID_NUMBER": "an ID number", "BANK_ACCOUNT": "a bank account number", "USERNAME": "a username",
         "PASSWORD": "a password", "IP_ADDRESS": "an IP address"}

# the rest of a password that XLM-R cut in the middle: "Kamal@" + "123"
_CUT_PASSWORD = re.compile(r"(?:[@#$%^&*_+=!-]*[A-Za-z0-9]+)*")


@dataclass(frozen=True)
class Limits:
    confirmed: float = 0.9           # L1 score that needs no second opinion for NIC and PHONE
    model: float = 0.85              # L2 score for every type without its own limit
    account_word: float = 0.5        # L2 score for BANK_ACCOUNT with a word such as "account" near it
    account_alone: float = 0.99      # ... and without one
    password_word: float = 0.5       # L2 score for PASSWORD with a word such as "password" near it
    account_digits: int = 15         # longer numbers are not Sri Lankan accounts (resources/sl/banks.csv)


LIMITS = Limits()


def type_of(d: Detection) -> str:
    """The type a user sees: NIC is stored as ID_NUMBER with a NIC_ subtype."""
    return "NIC" if d.label == "ID_NUMBER" and (d.subtype or "").startswith("NIC_") else d.label


def _overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _regex_side(d: Detection, spans: list[dict], limits: Limits) -> Detection | None:
    """The L1 candidate if it is accepted, with a note when XLM-R agrees."""
    kind = type_of(d)
    agrees = max((s["score"] for s in spans if s["label"] == kind and _overlap(d.start, d.end, s["start"], s["end"])), default=0.0)
    sure = agrees >= limits.model
    if kind in ("NIC", "PHONE"):
        ok = d.score >= limits.confirmed or sure
    elif kind == "IP_ADDRESS":
        ok = sure
    else:
        ok = d.score >= 0.5
    if not ok:
        return None
    return replace(d, score=max(d.score, agrees), layer="L1+L2", reasons=(*d.reasons, "the sentence supports it")) if sure else d


def _model_side(text: str, s: dict, limits: Limits) -> Detection | None:
    """The L2 span as a detection if it is accepted without regex."""
    kind, a, b = s["label"], s["start"], s["end"]
    if kind in FORMAT_TYPES:
        return None
    if kind == "PASSWORD":
        b += len(_CUT_PASSWORD.match(text, b).group()) if not text[b - 1].isalnum() or text[b:b + 1].isdigit() else 0
    limit, why = limits.model, [f"the sentence reads like {NAMES[kind]}"]
    if kind == "BANK_ACCOUNT":
        if len(re.sub(r"\D", "", text[a:b])) > limits.account_digits:
            return None
        word = near("account", text, a, b)
        limit = limits.account_word if word else limits.account_alone
        why += ["account word nearby"] if word else []
    elif kind == "PASSWORD" and near("password", text, a, b):
        limit = limits.password_word
        why.append("password word nearby")
    return Detection(a, b, kind, None, text[a:b], s["score"], "xlmr", tuple(why), layer="L2") if s["score"] >= limit else None


def merge(text: str, found: list[Detection], spans: list[dict] | None, limits: Limits = LIMITS) -> list[Detection]:
    """`found` = detect(text, 0); `spans` = XLM-R's answer [{start, end, label, score}], None when there is no model.
    In order, never overlapping. Where both layers claim the same text, regex wins only with a distinctive format or a
    supporting word."""
    if spans is None:
        return [d for d in found if d.score >= 0.5]
    first = [x for d in found if (x := _regex_side(d, spans, limits))]
    second = [x for s in spans if (x := _model_side(text, s, limits))]
    whole = [s for s in second if s.label == "PASSWORD"]
    first = [d for d in first if d.label != "PASSWORD" or not any(s.start <= d.start and d.end <= s.end for s in whole)]
    ranked = sorted(first, key=lambda d: -d.score)
    out: list[Detection] = []
    for d in [*(d for d in ranked if d.score >= limits.confirmed), *sorted(second, key=lambda d: -d.score),
              *(d for d in ranked if d.score < limits.confirmed)]:
        if not any(_overlap(d.start, d.end, o.start, o.end) for o in out):
            out.append(d)
    return sorted(out, key=lambda d: d.start)


class Detector:
    """text -> merged detections. `tagger` is a src.ner.predict.Tagger, or None for regex alone."""

    def __init__(self, tagger=None, limits: Limits = LIMITS):
        self.tagger, self.limits = tagger, limits

    @classmethod
    def load(cls, model_dir, device=None, limits: Limits = LIMITS) -> "Detector":
        from ..ner.predict import Tagger
        return cls(Tagger.load(model_dir, device), limits)

    def __call__(self, text: str) -> list[Detection]:
        return merge(text, detect(text, 0), self.tagger(text) if self.tagger else None, self.limits)


if __name__ == "__main__":
    for det in Detector.load(sys.argv[1])(" ".join(sys.argv[2:]) or sys.stdin.read()):
        print(f"{type_of(det)}  {det.value!r}  {det.layer}  score {det.score:.2f}  ({'; '.join(det.reasons)})")
