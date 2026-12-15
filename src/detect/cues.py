"""Context words for the L1 regex engine, in English, romanised Sinhala/Tamil, Sinhala and Tamil script.

A cue near a number says what the number is. Latin cues match whole words (an ending such as "eka" or
"-ku" may follow); Sinhala and Tamil cues match as substrings, because endings attach to the word.

Chosen from general knowledge and the TRAIN split only. The held-out wordings used by the validate and
test hard negatives (sl_gen.negatives.HELDOUT) are deliberately NOT copied here, so the false-positive
rate on those splits measures wordings the engine was never given.
Sinhala/Tamil entries written by the agent: needs native review.
"""

from __future__ import annotations

import re

LATIN = {
    "nic": r"n\.?i\.?c\.?|national id(?:entity)?(?: card)?|id(?:entity)? card|id (?:no|number|num)|id"
           r"|h[ae]nd?unum ?path?|haedunumpath|jathika|adaiyaala attai|adayala attai|adaiyala attai|desiya",
    "phone": r"phone|telephone|tel|mobile|mob|cell|call|contact|whats ?app|viber|sms|fax|hotline|land ?line"
             r"|dh?urakathana|dh?urakathanaya|tholaipesi|tholaipaesi|kaipesi|alaipesi",
    "plate": r"(?:licen[cs]e|number|registration|reg) ?plates?|plates?|vehicles?|car|van|bus|lorry|truck|motor ?(?:bike|cycle)"
             r"|bike|three ?wheeler|tuk ?tuk|registration(?: (?:no|number))?|registered|licen[cs]e|reg(?:\.|istration)? ?no"
             r"|wahan(?:a|aya|aye)?|vahan(?:a|aya|aye)?|liyapadinchi?|liyapadincha|vaaganam?|vaagana|vahanam|thahaduwa|thadapuwa|(?:ilakka ?)?thagadu",
    "chassis": r"vin|chassis|vehicle id(?:entification)?(?: (?:no|number))?|frame (?:no|number)",
    "cvv": r"cvv2?|cvc2?|cid|card verification (?:value|code)|security code",
    "card": r"cards?|credit|debit|visa|master ?card|amex|kaad|kaadpath",
    "version": r"version|ver|firmware|build|release|v",
    # other numbered things: not personal identifiers
    "document": r"invoices?|receipts?|orders?|tracking|parcels?|packages?|shipments?|batch(?:es)?|lot|sku|products?"
                r"|serial|model|part (?:no|number)|quantity|qty|ticket|coupon|voucher",
    # other personal numbers that share a shape with a NIC, a phone or a plate
    "account": r"accounts?|a/c|acc(?:t)?|iban|ginum(?:a|e)?|giniuma?|kanakku|vangi kanakku",
}
NATIVE = {
    "nic": ["හැඳුනුම්පත", "හැදුනුම්පත", "ජාතික හැඳු", "அடையாள அட்டை", "அடையாள எண்", "தேசிய அடையாள"],
    "phone": ["දුරකථන", "දුරකතන", "ජංගම", "ඇමතු", "අමතන්න", "ෆැක්ස්", "தொலைபேசி", "கைபேசி", "அலைபேசி",
              "மொபைல்", "அழை", "தொலைநகல்", "தொடர்பு", "සම්බන්ධ"],
    "plate": ["වාහන", "තහඩු", "ලියාපදිංචි", "රථ", "වෑන්", "වාහනය", "வாகன", "தகடு", "தகட்", "தட்டு", "பதிவு எண்", "பதிவு இலக்க", "கார்"],
    "chassis": ["චැසි", "වාහන හඳුනාගැනීමේ", "சேஸ்", "வாகன அடையாள"],
    "cvv": ["ආරක්ෂක කේත", "பாதுகாப்பு குறியீ"],
    "card": ["කාඩ්", "ණය", "හර", "கார்டு", "அட்டை", "கிரெடிட்", "டெபிட்"],
    "version": ["අනුවාද", "பதிப்பு"],
    "document": ["ඉන්වොයිස", "රිසිට්", "ඇණවුම", "ට්‍රැකින්", "පාර්සල", "තොග", "භාණ්ඩ", "விலைப்பட்டியல்", "ரசீது", "ஆர்டர்",
                 "கண்காணிப்பு", "பொதி", "தொகுதி", "பொருள்"],
    "account": ["ගිණුම", "கணக்கு"],
}


def _compile(name: str) -> re.Pattern[str]:
    latin = rf"(?<![A-Za-z])(?:{LATIN[name]})(?![A-Za-z])"
    native = "|".join(re.escape(w) for w in NATIVE.get(name, []))
    return re.compile(latin + (f"|{native}" if native else ""), re.I)


CUES: dict[str, re.Pattern[str]] = {name: _compile(name) for name in LATIN}

LEFT, RIGHT = 60, 30          # characters looked at before / after a candidate
RIGHT_PENALTY = 12            # the word that names a number usually comes before it
BREAK_PENALTY = 15            # per line break or sentence end between the word and the number
_BREAK = re.compile(r"\n|[.!?](?=\s)")


def distance(name: str, text: str, start: int, end: int, left_only: bool = False) -> int | None:
    """Characters between the candidate and the nearest cue of this kind (None = no cue near)."""
    left = text[max(0, start - LEFT):start]
    best = None
    for m in CUES[name].finditer(left):
        d = len(left) - m.end() + BREAK_PENALTY * len(_BREAK.findall(left[m.end():]))
        best = d if best is None else min(best, d)
    if not left_only:
        right = text[end:end + RIGHT].split("\n", 1)[0]
        m = CUES[name].search(right)
        if m:
            d = m.start() + RIGHT_PENALTY + BREAK_PENALTY * len(_BREAK.findall(right[:m.start()]))
            best = d if best is None else min(best, d)
    return best


def names_it(wanted: str, others: tuple[str, ...], text: str, start: int, end: int, reach: int = 25) -> bool | None:
    """What the context says about a candidate: True = a `wanted` word is nearest; False = a word for
    something else comes just before it (within `reach`) and is nearer; None = the context is silent."""
    want = distance(wanted, text, start, end)
    against = [d for n in others if (d := distance(n, text, start, end, left_only=True)) is not None and d <= reach]
    if against and (want is None or min(against) < want):
        return False
    return True if want is not None else None
