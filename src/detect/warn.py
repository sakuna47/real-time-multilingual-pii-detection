"""L3: turn detections into a warning a person understands, and mask the text.

    from src.detect.warn import mask, unmask, warn
    found = detector(text)                        # src.detect.merge.Detector
    warning = warn(found)                         # level, title, one item per value with what / why / risk / advice
    masked, values = mask(text, found)            # "mage nama [NAME_1], call [PHONE_1]"
    unmask(reply, values)                         # puts the values back into the chatbot's reply, on the user's own PC

    python -m src.detect.warn data/models/xlmr_b3 "mage nama Kamal, NIC eka 902483459V"

Levels
  stop      a secret or a number that can be misused at once: password, card, NIC, other ID, bank account
  careful   reaches or describes a person: phone, email, address, date of birth, vehicle, username
  notice    a name, a place or an IP address. Often harmless (a famous name), so it is said softly
A name together with two or more details of a person (`DETAILS`) is raised to stop: together they point to one person.

"looks like" or "could be": on validate 97% of the model's answers with a score of .99 or more are right, but only 61% of those
below. The reasons are the rule that matched and that the model recognised the type. They are true for this answer, but they do
not say which words moved the model; that is studied offline with SHAP.

Languages: warn(found, language="si"). The English sentences below are the keys of resources/warnings/si.json and ta.json. Whole
sentences are translated, then {1} and {2} are filled in. A missing sentence stays English. Masks such as [NAME_1] never change.

A warning holds no value from the text unless personal=True, so the default is safe to log.
"""

from __future__ import annotations

import json
import re
import sys
from functools import cache

from ..common.paths import REPO_ROOT
from .merge import type_of
from .regex_engine import Detection

WARN_VERSION = "1.1"
LANGUAGES = ("en", "si", "ta")
LEVELS = ("notice", "careful", "stop")
SURE_MODEL, SURE_NUMBER = 0.99, 0.9          # score from which L2, and L1 for NIC and PHONE, is worded as sure
DETAILS = {"PHONE", "EMAIL", "ADDRESS", "DOB"}

TITLES = {"stop": "Stop and check before you send", "careful": "Check before you send", "notice": "A small note before you send"}
SHARE = "Remove or mask it if the chatbot does not need it."
# type: (level, name with article, mask, what can happen, what to do)
TYPES = {
    "PASSWORD": ("stop", "a password", "PASSWORD", "Anyone who sees it can open the account.",
                 "Never put a password in a chat. If you already sent it, change it."),
    "CREDIT_CARD": ("stop", "a payment card number", "CARD", "It can be used to take money from the card.",
                    "A chatbot never needs it. Mask it."),
    "CVV": ("stop", "a card security code (CVV)", "CVV", "With the card number it can be used to pay online.",
            "A chatbot never needs it. Mask it."),
    "NIC": ("stop", "a NIC number", "NIC", "It identifies one person, and it shows the birth date and sex.", SHARE),
    "ID_NUMBER": ("stop", "an ID number", "ID", "It identifies one person or organisation in official records.", SHARE),
    "BANK_ACCOUNT": ("stop", "a bank account number", "ACCOUNT", "With a name it can be used for fraud.", SHARE),
    "PHONE": ("careful", "a phone number", "PHONE", "Anyone who has it can call or message this person.", SHARE),
    "EMAIL": ("careful", "an email address", "EMAIL", "It can be used for spam or fake messages.", SHARE),
    "ADDRESS": ("careful", "an address", "ADDRESS", "It shows where a person lives or works.",
                "Remove or mask it. A town or district is often enough."),
    "DOB": ("careful", "a date of birth", "BIRTH_DATE", "It is often used to check who someone is.",
            "Remove or mask it. An age is often enough."),
    "VEHICLE_NUMBER": ("careful", "a vehicle number", "VEHICLE", "It can lead to the owner of the vehicle.", SHARE),
    "USERNAME": ("careful", "a username", "USERNAME", "It can link the text to someone's account.", SHARE),
    "PERSON": ("notice", "a person's name", "NAME", "It can show who the text is about.",
               "Fine for a famous person. For a private person, mask it."),
    "LOCATION": ("notice", "a place linked to a person", "PLACE", "With other details it can show who the text is about.",
                 "Usually fine alone. Mask it if the text is about a private person."),
    "IP_ADDRESS": ("notice", "an IP address", "IP", "It can point to a network or a device.", SHARE),
}

# the engine's reasons in plain words; "" = said elsewhere in the warning
_PLAIN = [(re.compile(p), t) for p, t in (
    (r"the sentence supports it", "The language model recognises it too."),
    (r"the sentence reads like (.+)", "The language model recognises it as {1}."),
    (r"a NIC reveals its holder's birth date and sex", ""),
    (r"matches the old NIC format", "It has the form of an old NIC: 9 digits and a letter, with a possible birth date."),
    (r"matches the new NIC format", "It has the form of a new NIC: 12 digits with a possible birth date."),
    (r"matches the email format", "It has the form of an email address."),
    (r"matches the (IPv\d) address format", "It has the form of an {1} address."),
    (r"Sri Lankan mobile prefix (\d+)", "It starts with {1}, a Sri Lankan mobile code."),
    (r"area code (\d+) \((.+)\)", "It starts with {1}, the area code of {2}."),
    (r"country code \+94", "It has the country code of Sri Lanka, +94."),
    (r"international number with a country code", "It has the form of an international phone number."),
    (r"(.+) number range", "It starts like a {1} card."),
    (r"the check digit is correct", "Its check digit is correct, as on a real card."),
    (r"3-4 digits next to a card security code word", "It stands next to a word such as CVV."),
    (r"number plate format", "It has the form of a number plate."),
    (r"old 'Sri' number plate format", "It has the form of an old number plate with ශ්‍රී."),
    (r"province code (\w+) \+ series \+ 4 digits", "It has the form of a number plate from the province {1}."),
    (r"chassis / VIN format", "It has the form of a chassis number."),
    (r"chassis number in the same row", "A chassis number stands in the same row."),
    (r"(\S+) word nearby", 'A word about "{1}" is near it.'),
    (r"but the words before it suggest (.+)", "But the words before it suggest {1}."),
    (r"but it is part of a longer number", "But it is part of a longer number."),
)]


_DECODED = re.compile(r"birth date (\S+), sex (female|male)")


@cache
def texts(language: str) -> dict[str, str]:
    """{English sentence: the same in `language`}"""
    if language not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}")
    return {} if language == "en" else json.loads((REPO_ROOT / "resources" / "warnings" / f"{language}.json").read_text(encoding="utf-8"))["texts"]


def say(language: str, text: str, *values: str) -> str:
    """`text` in this language, with the values (translated too when they are known words) in place of {1}, {2}."""
    t = texts(language)
    return re.sub(r"\{(\d)\}", lambda m: t.get(v := values[int(m[1]) - 1], v), t.get(text, text))


def plain(reason: str, language: str = "en") -> str | None:
    """The reason in plain words, "" if it is not repeated here, None if it is unknown."""
    for pattern, text in _PLAIN:
        if m := pattern.fullmatch(reason):
            return say(language, text, *m.groups())
    return None


def decoded(d: Detection, language: str = "en") -> str:
    """What a NIC reveals. Personal data."""
    m = _DECODED.fullmatch(d.decoded or "")
    return say(language, f"birth date {{1}}, sex {m[2]}", m[1]) if m else d.decoded or ""


def kind_of(d: Detection) -> str:
    return "CVV" if d.subtype == "CVV" else type_of(d)


def is_sure(d: Detection) -> bool:
    if d.layer == "L2":
        return d.score >= SURE_MODEL
    return d.layer == "L1+L2" or kind_of(d) not in ("NIC", "PHONE") or d.score >= SURE_NUMBER


def _same(d: Detection) -> tuple[str, str]:
    """Two spellings of one value: "077 482 9163" and "0774829163", "Kamal" and "KAMAL"."""
    return kind_of(d), re.sub(r"\s+" if kind_of(d) in ("PERSON", "LOCATION", "ADDRESS", "PASSWORD") else r"[\s()-]+",
                              " " if kind_of(d) in ("PERSON", "LOCATION", "ADDRESS", "PASSWORD") else "",
                              d.value if kind_of(d) == "PASSWORD" else d.value.casefold())


def groups(found: list[Detection]) -> list[list[Detection]]:
    """One group per value, in the order of the text."""
    out: dict[tuple[str, str], list[Detection]] = {}
    for d in sorted(found, key=lambda d: d.start):
        out.setdefault(_same(d), []).append(d)
    return list(out.values())


def _names(kinds: list[str], language: str) -> str:
    """The kinds as one list: a phone number, an address and a date of birth."""
    words = [say(language, TYPES[k][1]) for k in kinds]
    return words[0] if len(words) == 1 else say(language, "{1} and {2}", ", ".join(words[:-1]), words[-1])


def _item(group: list[Detection], personal: bool, language: str) -> dict:
    best = max(group, key=lambda d: (is_sure(d), d.score))
    kind, sure = kind_of(best), is_sure(best)
    level, name, _, risk, advice = TYPES[kind]
    why = [w for r in best.reasons if (w := r if (p := plain(r, language)) is None else p)]
    item = {"type": kind, "level": level, "sure": sure, "spans": [[d.start, d.end] for d in group],
            "what": say(language, "This looks like {1}." if sure else "This could be {1}, but it is not certain.", name),
            "why": why, "risk": say(language, risk), "advice": say(language, advice)}
    if personal:
        item["value"] = best.value
        if best.decoded:
            item["risk"] += " " + say(language, "This one says: {1}.", decoded(best, language))
    return item


def warn(found: list[Detection], personal: bool = False, language: str = "en") -> dict:
    """The warning for one prompt. `level` is None when there is nothing to say."""
    items = [_item(g, personal, language) for g in groups(found)]
    if not items:
        return {"version": WARN_VERSION, "level": None, "title": "", "summary": say(language, "No personal data found."), "together": "", "items": []}
    kinds = list(dict.fromkeys(i["type"] for i in items))
    level = max((i["level"] for i in items), key=LEVELS.index)
    together, details = "", [k for k in kinds if k in DETAILS]
    if "PERSON" in kinds and len(details) >= 2:
        level = "stop"
        together = say(language, "A name with {1} can point to one person.", _names(details, language))
    items.sort(key=lambda i: (-LEVELS.index(i["level"]), i["spans"][0][0]))
    names = _names(list(dict.fromkeys(i["type"] for i in items)), language)
    summary = "Your message seems to contain {1}." if any(i["sure"] for i in items) else "Your message may contain {1}."
    return {"version": WARN_VERSION, "level": level, "title": say(language, TITLES[level]), "together": together,
            "summary": say(language, summary, names), "items": items}


def tags(text: str, found: list[Detection]) -> dict[int, str]:
    """{start: mask} for every detection, such as {10: "[NAME_1]"}. The same value gets the same mask."""
    names, count, out = {}, {}, {}
    for d in sorted(found, key=lambda d: d.start):
        key, word = _same(d), TYPES[kind_of(d)][2]
        while key not in names:
            count[word] = count.get(word, 0) + 1
            if (tag := f"[{word}_{count[word]}]") not in text:              # the user may have typed "[NAME_1]"
                names[key] = tag
        out[d.start] = names[key]
    return out


def mask(text: str, found: list[Detection], keep: set[int] = frozenset()) -> tuple[str, dict[str, str]]:
    """(masked text, {mask: value}). `keep` = start positions the user wants to leave as they are.
    The second part is personal data: it stays on the user's PC."""
    hide = sorted((d for d in found if d.start not in keep), key=lambda d: d.start)
    names, values, out, last = tags(text, hide), {}, [], 0
    for d in hide:
        values.setdefault(names[d.start], d.value)
        out += [text[last:d.start], names[d.start]]
        last = d.end
    return "".join([*out, text[last:]]), values


def unmask(text: str, values: dict[str, str]) -> str:
    """The text with the values back in place of their masks."""
    return re.sub(r"\[[A-Z_]+_\d+\]", lambda m: values.get(m.group(), m.group()), text)


def as_text(w: dict) -> str:
    lines = [f"[{(w['level'] or 'ok').upper()}] {w['title']}".strip(), w["summary"], *([w["together"]] if w["together"] else [])]
    for i in w["items"]:
        lines += ["", f"- {i.get('value', i['type'])}: {i['what']}", *(f"    why: {x}" for x in i["why"]), f"    risk: {i['risk']}", f"    do: {i['advice']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    from .merge import Detector
    message = " ".join(sys.argv[2:]) or sys.stdin.read()
    spans = Detector.load(sys.argv[1])(message)
    print(as_text(warn(spans, personal=True)), "\n\nmasked:", mask(message, spans)[0])
