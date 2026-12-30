"""Context words for the L1 regex engine, in English, romanised Sinhala/Tamil, Sinhala and Tamil script.

Two questions are asked about a number:
  near(kind, ...)    is a word of this kind close by?              -> confirms ("call 077...")
  named(kinds, ...)  does such a word name exactly this number?    -> contradicts ("order number 077...")
Contradicting needs the stricter test: "my order is late, call 0771234567" is still a phone number.

Latin cues match whole words; Sinhala and Tamil cues must start a word, and endings may follow.
Chosen from general knowledge and the TRAIN split only. The held-out wordings used by the validate and
test hard negatives (sl_gen.negatives.HELDOUT) are deliberately NOT copied here, so the false-positive
rate on those splits measures wordings the engine was never given.
Sinhala/Tamil entries written by the agent: needs native review.
"""

from __future__ import annotations

import re

# "order id", "student id", "session id" are not identity cards: a bare "id" counts only at the start of a
# phrase or after one of these words
_OWNER = (r"(?:my|your|his|her|their|our|the|national|nic|lankan|mage|magey|mama|oyage|oyaage|eyage"
          r"|en|enoda|ennoda|enathu|ungal|unga)")
LATIN = {
    "nic": r"n\.?i\.?c\.?|national id(?:entity)?(?: card)?|identity (?:card|no|number)|id card"
           rf"|{_OWNER} id(?: (?:no|number|num))?|(?<![A-Za-z][ _-])id(?: (?:no|number|num))?"
           r"|h[ae]nd?unum ?path?\w*|haedunumpath\w*|ad[ai]{1,2}yaala attai|adayala attai",
    "phone": r"phones?|telephone|tel|mobile|mob|cell|calls?|calling|contact|whats ?app|viber|imo|sms|fax|hotline"
             r"|land ?line|dial|dh?urakathana\w*|amathanna|tholaip[ae]{1,2}si|kaip[ae]{1,2}si|alaip[ae]{1,2}si",
    "plate": r"(?:licen[cs]e|number|registration|reg) ?plates?|plates?|vehicles?|cars?|van|bus|lorry|truck|jeep|scooter"
             r"|motor ?(?:bike|cycle)s?|bike|three ?wheel(?:er)?|tuk ?tuk|registration(?: (?:no|number))?|registered (?:plate|no|number)"
             r"|licen[cs]e|reg(?:\.|istration)? ?no|[wv]ahan(?:a|aya|aye|ayee|ayehi|e)?|liyapadinchi?|liyapadincha"
             r"|vaaganam?|vaagana|vahanam|thahaduwa|thadapuwa|(?:ilakka ?)?thagadu",
    "plate_word": r"plates?|registration|thahaduwa|thadapuwa|thagadu",        # names the plate itself
    "chassis": r"vin|chassis|vehicle id(?:entification)?(?: (?:no|number))?|frame (?:no|number)",
    "cvv": r"cvv2?|cvc2?|cvn|card verification (?:value|code|number)|security code|cid (?:no|number|code)",
    "card": r"cards?|credit|debit|visa|master ?card|amex|kaad|kaadpath|kaartu",
    "ip": r"ip|ipv[46]|server|host|dns|gateway",
    "version": r"version|ver\.?|firmware|build|release|v|section|chapter|clause",
    # other numbered things: not personal identifiers
    "document": r"invoices?|receipts?|orders?|tracking|parcels?|packages?|shipments?|batch(?:es)?|lot|sku|products?"
                r"|serial|model|parts?|quantity|qty|tickets?|coupons?|vouchers?|commit|hash",
    # other personal numbers that share a shape with a NIC, a phone or a plate
    "account": r"accounts?|a/c|acc(?:t)?|iban|ginum(?:a|e)?|giniuma?|kanakku|vangi kanakku",
    "password": r"pass ?words?|passcodes?|passwd|pwd|pw",              # used by the merger and the password rule
}
NATIVE = {                         # regular expressions, matched only at the start of a word
    "nic": ["හැඳුනුම්පත", "හැදුනුම්පත", "ජාතික හැඳු", "அடையாள அட்டை", "அடையாள எண்", "தேசிய அடையாள"],
    "phone": ["දුරකථන", "දුරකතන", "ජංගම", "ඇමතු", "ඇමතී", "අමතන්න", "ෆැක්ස්", "සම්බන්ධ(?!යෙන්)", "தொலைபேசி", "கைபேசி",
              "அலைபேசி", "மொபைல்", "அழை", "தொலைநகல்", "தொடர்பு(?!டைய)"],
    "plate": ["වාහන", "තහඩු", "ලියාපදිංචි", "රථ", "වෑන්", "කාර්(?!ය)", "බස්(?![඀-෿])", "ලොරි", "යතුරුපැදි",
              "மோட்டார்", "வாகன", "தகடு", "தகட்", "தட்டு(?!ப்பா)", "பதிவு எண்", "பதிவு இலக்க", "கார்(?!டு)", "பைக்", "லாரி"],
    "plate_word": ["තහඩු", "අංක තහඩු", "ලියාපදිංචි", "රථ වාහන", "தகடு", "தகட்", "தட்டு(?!ப்பா)", "இலக்கத் தக"],
    "chassis": ["චැසි", "වාහන හඳුනාගැනීමේ", "சேஸ்", "வாகன அடையாள"],
    "cvv": ["ආරක්ෂක කේත", "பாதுகாப்பு குறியீ"],
    "card": ["කාඩ්", "ණයපත", "கார்டு", "கடன் அட்டை", "கிரெடிட்", "டெபிட்"],
    "version": ["අනුවාද", "பதிப்பு"],
    "document": ["ඉන්වොයිස", "රිසිට්", "ඇණවුම", "ට්‍?රැකින්", "පාර්සල", "තොග", "භාණ්ඩ", "விலைப்பட்டியல்", "ரசீது",
                 "ஆர்டர்", "கண்காணிப்பு", "பொதி", "தொகுதி", "பொருள்"],
    "account": ["ගිණුම", "கணக்கு"],
    "password": ["මුරපද", "கடவுச்சொ", "පාස්වර්ඩ්", "பாஸ்வேர்ட்"],        # the last two: "password" as people say it
}
_WORD = "඀-෿஀-௿‌‍"          # Sinhala, Tamil and their joiners


def _compile(name: str) -> re.Pattern[str]:
    latin = rf"(?<![A-Za-z])(?:{LATIN[name]})(?![A-Za-z])"
    native = "|".join(NATIVE.get(name, []))
    return re.compile(latin + (f"|(?<![{_WORD}])(?:{native})" if native else ""), re.I)


CUES: dict[str, re.Pattern[str]] = {name: _compile(name) for name in LATIN}

LEFT, RIGHT = 60, 30          # characters looked at before / after a candidate
BREAK_PENALTY = 15            # per line break or sentence end between the word and the number
MARGIN = 40                   # longer than any cue, so a word cut off by the window edge is never taken for a cue
_BREAK = re.compile(r"\n|[.!?](?=\s)")

# words that may stand between a cue and the number it names: "order number eka: X"
_LINK = re.compile(
    r"numbers?|num|no|nos|code|id|eka|eke|ekata|ekak|anka|ankaya|ankaye|kethaya|en|enn|ilakkam|is|was|the"
    r"|අංකය|අංකයේ|අංක|කේතය|එක|එකේ|එකට|எண்|எண்ணை|எண்ணுக்கு|இலக்கம்|குறியீடு|குறியீட்டு", re.I)
_NEXT_NUMBER = re.compile(r"\W{0,4}(?:(?:no|number|num|eka|is|අංකය|எண்)\W{0,4}){0,2}\+?[0-9]", re.I)
_OWN_WORD = re.compile(rf"[A-Za-z{_WORD}'-]*")
_TOKEN = re.compile(rf"[A-Za-z{_WORD}]+|[0-9]+")


def near(kind: str, text: str, start: int, end: int, reach: int = LEFT) -> bool:
    """A cue of this kind is within `reach` characters before the candidate, or within RIGHT characters after it
    on the same line (unless it introduces the next number: "X, phone 077...")."""
    cue = CUES[kind]
    for m in cue.finditer(text, max(0, start - LEFT), start):     # look-behind still sees the text before `pos`
        if start - m.end() + BREAK_PENALTY * len(_BREAK.findall(text, m.end(), start)) <= reach:
            return True
    stop = text.find("\n", end, end + RIGHT + MARGIN)
    for m in cue.finditer(text, end, stop if stop >= 0 else min(len(text), end + RIGHT + MARGIN)):
        if m.start() - end > RIGHT or _BREAK.search(text, end, m.start()):
            break
        if not _NEXT_NUMBER.match(text, m.end()):
            return True
    return False


def follows(kind: str, text: str, end: int, gap: int = 12) -> bool:
    """A cue of this kind comes right after the candidate: "57 4434 number plate", "1992... is my NIC"."""
    m = CUES[kind].search(text, end, min(len(text), end + gap + MARGIN))
    return bool(m) and m.start() - end <= gap and not re.search(r"[.!?\n0-9]", text[end:m.start()]) \
        and not _NEXT_NUMBER.match(text, m.end())


def named(kinds: tuple[str, ...], text: str, start: int, gap: int = 50) -> str | None:
    """The kind whose cue names this number directly, with only linking words between them."""
    for kind in kinds:
        for m in CUES[kind].finditer(text, max(0, start - gap), start):
            between = text[_OWN_WORD.match(text, m.end(), start).end():start]      # skip an ending on the cue itself
            between = re.sub(r"(?i)(?<![a-z])no\.", "no", between)
            if not re.search(r"[,.;!?\n]", between) and all(_LINK.fullmatch(w) for w in _TOKEN.findall(between)):
                return kind
    return None
