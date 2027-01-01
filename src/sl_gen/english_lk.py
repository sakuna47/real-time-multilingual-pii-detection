"""English prompts with Sri Lankan details, and the training file of `xlmr_b4` (no LLM calls, nothing paid).

    python -m src.sl_gen.english_lk names --part 1/3   # -> data/review/english_lk/, slow; also 2/3 and 3/3
    python -m src.sl_gen.english_lk build      # -> data/splits/english_lk/   train, validate, test
    python -m src.sl_gen.english_lk mix        # -> data/splits/english_mix/  train, validate for src.ner.train

The Sri Lankan dataset has no prompt that is fully English, and stage B saw no English at all, so XLM-R forgot part of
stage A (docs/agents/STATUS.md, "Ablation"). `build` makes what a Sri Lankan user writes in English:

  chat       real WildChat prompts in which an LLM had put placeholders before they were translated (answers of the paid
             runs, read from the cache)
  document   Nemotron-PII texts with their values replaced
  direct     one of the sentences below ("My NIC is ..."), alone or after a real chat prompt
  lookalike  a real chat prompt without personal data + a harmless number, or the same sentence after a `chat` text

Every text keeps the split of its source prompt (src/pii_data/split.py), so the English form of a Sinhala test prompt can
only be in test. Validate and test use other wordings, names and places than train. Prompts that are nearly the same as
one in another split are dropped (near_copies). Many chat prompts hold a name that nobody labelled. `names` looks for them
with XLM-R, and `build` leaves such a prompt out: in train always, in validate and test only when the name is real
(each one was read), so that a false alarm of the model stays in the test.

`mix` puts all Sri Lankan training prompts (sri_lankan_mixed/train), these English ones and a share of the stage A prompts
into one file. Nothing Sri Lankan is taken away.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..common.excluded import excluded_sources
from ..common.paths import data_root, sources_dir
from ..common.runinfo import git_commit, utc_now
from ..pii_data.manifest import write_manifest
from ..pii_data.near_copies import key, near_copies, pieces
from ..pii_data.record import SCHEMA_VERSION, iter_jsonl, validate_record
from ..pii_data.split import split_of
from ..translate.fill import fill, label_set_for
from ..translate.mask import mask
from ..translate.steps import check_insert
from .mixed import after, join
from .negatives import KIND_TO_SPEC, has_identifier, value_for
from .personas import PersonaFactory
from .varieties import Variety

ENGLISH = Variety("en", "en", "Latn", romanized=False, code_mixed=False, p_native_names=0.0)
SPLIT_FILE = {"train": "train", "dev": "validate", "test": "test"}      # `split` value -> file name
SIZES = {
    "train": {"document": 2000, "direct": 900, "direct_after_prompt": 600, "lookalike": 900, "lookalike_in_pii": 500},
    "dev": {"document": 250, "direct": 80, "direct_after_prompt": 120, "lookalike": 200, "lookalike_in_pii": 100},
    "test": {"document": 350, "direct": 120, "direct_after_prompt": 180, "lookalike": 300, "lookalike_in_pii": 150},
}
STAGE_A_PROMPTS = 8000                 # of 35,153: enough to remember, and Sri Lankan prompts stay the larger part
STAGE_A_VALIDATE = 400                 # for the choice of the epoch only; the score uses all 1,912
MAX_CHARS = 1200
NAMES = "review/english_lk"           # names.*.jsonl: what a model found
# found in validate and test, read in the prompt, and not a person: a team, a worm, a place, a game word, a restaurant, companies, an ethnicity, a legal word
NOT_NAMES = {"Clemson", "Mesostoma Ehrenbergii", "Lugashak", "Draconic", "Zizzi", "J glocal", "Britton", "Lululemon", "Affiant"}

# what a slot of the sentences below stands for: (label, subtype, part)
SLOTS = {"NAME": ("PERSON", None, "full"), "FIRST": ("PERSON", None, "first"), "NIC": ("ID_NUMBER", None, "full"),
         "PASSPORT": ("ID_NUMBER", "PASSPORT", "full"), "LICENCE": ("ID_NUMBER", "DRIVING_LICENCE", "full"),
         "PHONE": ("PHONE", "MOBILE", "full"), "HOME": ("PHONE", "LANDLINE", "full"), "EMAIL": ("EMAIL", None, "full"),
         "ADDRESS": ("ADDRESS", None, "full"), "CITY": ("LOCATION", None, "full"), "DOB": ("DOB", None, "full"),
         "BANK": ("BANK_ACCOUNT", None, "full"), "CARD": ("CREDIT_CARD", "NUMBER", "full"),
         "PLATE": ("VEHICLE_NUMBER", "PLATE", "full"), "USER": ("USERNAME", None, "full"),
         "PASSWORD": ("PASSWORD", None, "full"), "IP": ("IP_ADDRESS", None, "full")}

SENTENCES = {
    "train": [
        "My NIC is {NIC}.", "my nic number is {NIC}", "NIC: {NIC}", "Here is my national identity card number: {NIC}.",
        "I am {NAME} and my NIC number is {NIC}.", "My name is {NAME}. I live in {CITY}.", "Hi, I'm {FIRST} from {CITY}.",
        "You can call me on {PHONE}.", "call me on {PHONE}", "My phone number is {PHONE} and my email is {EMAIL}.",
        "Mobile: {PHONE}\nHome: {HOME}", "Please contact {NAME} on {PHONE}.", "My address is {ADDRESS}.",
        "I live at {ADDRESS}. My number is {PHONE}.", "Send the parcel to {NAME}, {ADDRESS}, phone {PHONE}.",
        "I was born on {DOB}.", "Name: {NAME}\nDate of birth: {DOB}\nNIC: {NIC}\nAddress: {ADDRESS}",
        "My date of birth is {DOB} and my NIC is {NIC}.", "Please deposit the money to account number {BANK}.",
        "My bank account number is {BANK}, the name on it is {NAME}.", "My passport number is {PASSPORT}.",
        "I am {NAME}, passport no {PASSPORT}, travelling from {CITY}.", "My driving licence number is {LICENCE}.",
        "My email is {EMAIL}", "email it to {EMAIL} please", "My username is {USER} and my password is {PASSWORD}.",
        "login: {USER}\npassword: {PASSWORD}", "I can't log in with the password {PASSWORD}.",
        "The server IP is {IP}.", "My vehicle number is {PLATE}, registered to {NAME}.",
        "My card number is {CARD}.", "Yours sincerely,\n{NAME}\n{PHONE}", "Thanks,\n{FIRST}",
        "Write a leave letter for {NAME}, NIC {NIC}.", "Fill this form for me. Full name {NAME}, NIC {NIC}, mobile {PHONE}.",
        "My wife {NAME} was born on {DOB}, her NIC is {NIC}.", "The tenant is {NAME} (NIC {NIC}) of {ADDRESS}.",
        "Make a CV for me: {NAME}, {ADDRESS}, {PHONE}, {EMAIL}.",
    ],
    "heldout": [
        "Use {NIC} as the ID card number.", "The applicant's NIC no. is {NIC}", "ID card no - {NIC}",
        "This is {NAME} speaking, NIC {NIC}, from {CITY}.", "I'm {NAME}, currently living in {CITY}.",
        "Reach me at {PHONE} after 5.", "whatsapp me {PHONE}", "Contact details: {PHONE}, {EMAIL}",
        "Our land line is {HOME} and my cell is {PHONE}.", "Ask for {NAME} when you ring {PHONE}.",
        "Deliver it to {ADDRESS}.", "We moved to {ADDRESS} last month, new number {PHONE}.",
        "Birthday: {DOB}", "Applicant {NAME}, born {DOB}, holder of NIC {NIC}, resident at {ADDRESS}.",
        "Transfer the rent to {BANK}, account holder {NAME}.", "Account no. {BANK}",
        "The passport {PASSPORT} belongs to {NAME}.", "Licence no {LICENCE} was issued to {NAME}.",
        "Reply to {EMAIL}, not to this address.", "User {USER} cannot sign in, the password {PASSWORD} is rejected.",
        "pw is {PASSWORD}", "The login came from {IP}.", "The car {PLATE} is owned by {NAME}.",
        "Charge it to card {CARD}.", "Kind regards\n{NAME}\n{ADDRESS}",
        "Draft a complaint to the police from {NAME}, ID {NIC}, tel {PHONE}.",
        "Can you check if NIC {NIC} matches the birthday {DOB}?",
    ],
}

SIMPLE_WORDS = {"train": ["sunflower", "welcome", "Lanka", "cricket", "letmein", "mypass", "dragon", "admin"],
                "heldout": ["butterfly", "secret", "Ceylon", "football", "openup", "qwerty", "tiger", "user"]}

# harmless numbers with the shape of an NIC, a phone, a card, a number plate or an account
LOOKALIKES = {
    "train": {
        "invoice_number": ["The invoice number is {X}.", "Invoice no: {X}", "I am asking about invoice {X}."],
        "tracking_number": ["The parcel tracking number is {X}.", "Track my parcel: {X}", "tracking id {X}"],
        "date_number": ["It applies from {X}.", "The file is dated {X}.", "backup_{X}.zip"],
        "product_code": ["The product code is {X}.", "Product code: {X}", "I want to order {X}."],
        "order_number_card": ["My order number is {X}.", "Order no. {X}", "I have not received order {X}."],
        "batch_code_plate": ["The batch code is {X}.", "Batch {X}", "Check batch code {X} please."],
        "receipt_number_account": ["The receipt number is {X}.", "Receipt no {X}", "I lost receipt {X}."],
    },
    "heldout": {
        "invoice_number": ["The bill is marked {X}.", "Bill number {X}"],
        "tracking_number": ["The courier reference is {X}.", "Courier ref {X}"],
        "date_number": ["It is scheduled for {X}.", "The version is {X}."],
        "product_code": ["See item {X}.", "Item code {X}"],
        "order_number_card": ["The transaction reference is {X}.", "Transaction ref {X}"],
        "batch_code_plate": ["The stock code is {X}.", "Stock code {X}"],
        "receipt_number_account": ["The payment reference is {X}.", "Payment ref {X}"],
    },
}

_STATES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|"
           "Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|"
           "Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|"
           "Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|"
           "West Virginia|Wisconsin|Wyoming|[A-Z]{2}")
LOCAL_WORDS = [
    (re.compile(rf"(\{{(?:LOCATION|ADDRESS)_\d+\}}),? (?:{_STATES})\b(?!')"), r"\1"),
    (re.compile(r"\bsocial security (?:number|no\.?)", re.I), "NIC number"), (re.compile(r"\bSSN\b"), "NIC"),
    (re.compile(r"\bdriver'?s? licen[sc]e", re.I), "driving licence"),
    (re.compile(r"\bzip ?code\b", re.I), "postal code"),
]


class SimplePasswords(PersonaFactory):
    """Personas with the passwords that people really use: "kamal1998", "sunflower12", "482913". The normal ones all hold a symbol, and
    XLM-R learned that a password must have one (the rule in src/detect finds simple ones after a password word)."""

    def make(self, k: int, female: bool | None = None):
        p = super().make(k, female)
        rng = random.Random(f"simple:{self.seed}:{k}")
        word = rng.choice([p.first["latin"].split()[0].lower(), p.first["latin"].split()[0], *SIMPLE_WORDS[self.pool or "train"]])
        p.password = rng.choice([f"{word}{rng.randint(1, 9999)}", f"{word}{p.dob.year}", str(rng.randint(1000, 99999999))])
        return p


def _share(*parts) -> str:
    return hashlib.sha256(":".join(map(str, ("english_lk", *parts))).encode()).hexdigest()


def localise(masked: str) -> str:
    """American words around the placeholders -> the ones used in Sri Lanka."""
    for pattern, new in LOCAL_WORDS:
        masked = pattern.sub(new, masked)
    return masked


def slots_of(sentence: str) -> tuple[str, dict[str, dict]]:
    """'My NIC is {NIC}.' -> ('My NIC is {ID_NUMBER_1}.', slots) in the form that `fill` reads."""
    count, slots = Counter(), {}

    def one(m):
        label, subtype, part = SLOTS[m.group(1)]
        count[label] += 1
        token = f"{{{label}_{count[label]}}}"
        slots[token] = {"label": label, "subtype": subtype, "part": part, "original": "",
                        "entity": "p1" if label == "PERSON" else "primary"}
        return token
    return re.sub(r"\{([A-Z]+)\}", one, sentence), slots


def cached_inserts(sources: dict[str, dict], cache: Path) -> dict[str, dict]:
    """{WildChat id: {text, slots}} from the stored answers of the paid `insert` step."""
    import sqlite3
    where = defaultdict(set)
    parts = {i: pieces(r) for i, r in sources.items()}
    for i, ps in parts.items():
        for p in ps:
            where[p].add(i)
    out: dict[str, dict] = {}
    db = sqlite3.connect(f"file:{cache.as_posix()}?mode=ro", uri=True)
    try:
        rows = db.execute("select response from responses where response like '%suitable%' order by key").fetchall()
    finally:
        db.close()
    for (response,) in rows:
        try:
            items = json.loads(json.loads(response)["text"])["items"]
        except (ValueError, KeyError, TypeError):
            continue
        for it in items if isinstance(items, list) else ():
            text = it.get("text") if isinstance(it, dict) and it.get("suitable") else None
            if not text:
                continue
            votes = Counter(i for p in pieces({"text": text}) for i in where.get(p, ()))
            for i, _ in sorted(votes.items(), key=lambda x: (-x[1], x[0]))[:3]:       # by id where equal: the same result in every run
                if i in out:
                    continue
                made, _ = check_insert(sources[i]["text"], it)
                if made and made["suitable"]:
                    out[i] = {"text": made["text"], "slots": made["slots"]}
                    break
    return out


def record(kind: str, source: dict, split: str, text: str, spans: list[dict], distractors: list[dict], n: int, ext: dict,
           label_set: str | None = None) -> dict | None:
    """A v1 record, or None when it is not valid."""
    rec = {
        "schema_version": SCHEMA_VERSION, "id": f"en-lk:en:{split}-{kind}-{n}", "text": text, "spans": spans,
        "label_set": label_set_for(spans, label_set),
        "language": {"primary": "en", "langs": ["en"], "scripts": ["Latn"], "code_mixed": False, "romanized": False},
        "domain": source.get("domain") or "chat_prompt", "region": "LK",
        "origin": {"method": "template_filled", "dataset": (source.get("origin") or {}).get("dataset"),
                   "source_id": (source.get("origin") or {}).get("source_id"), "parent_id": source["id"],
                   "template_id": f"en-lk:{kind}", "license": (source.get("origin") or {}).get("license")},
        "generation": {"pipeline": "src.sl_gen.english_lk", "pipeline_version": "1.0", "git_commit": git_commit(),
                       "seed": None, "created_at": utc_now(), "models": []},
        "validation": {"status": "auto_passed", "checks": {"schema": True, "spans_match": True}},
        "implicit": None, "distractors": distractors, "split": split, "group": source["id"],
        "tags": ["english_lk"] + (["hard_negative"] if distractors and not spans else []),
        "ext": {"variety": "en", "mix": kind, **ext},
    }
    return None if validate_record(rec) else rec


class Builder:
    """Makes the records of one split. `prompts` are chat prompts without personal data, `inserts` those with placeholders."""

    def __init__(self, split: str, prompts: list[dict], inserts: list[tuple[dict, dict]], documents: list[dict], seed: int = 42):
        self.split, self.prompts, self.inserts, self.documents = split, prompts, inserts, documents
        self.words = "train" if split == "train" else "heldout"
        self.factory, self.simple = PersonaFactory(seed, pool=self.words), SimplePasswords(seed, pool=self.words)
        self.rng = random.Random(f"english_lk:{split}:{seed}")
        self.out: list[dict] = []
        self.texts: set[str] = set()
        self.failed: Counter = Counter()
        self.turn = 0

    def prompt(self) -> dict:
        self.turn += 1
        return self.prompts[(self.turn - 1) % len(self.prompts)]

    def filled(self, masked: str, slots: dict, seed_key: str, simple: bool = False) -> tuple[str, list[dict], list] | None:
        done, why = fill(masked, slots, ENGLISH, self.simple if simple else self.factory, seed_key=seed_key)
        if not done:
            self.failed[why.split("[")[0]] += 1
            return None
        return done["text"], done["spans"], []

    def add(self, kind: str, source: dict, piece, ext: dict, label_set: str | None = None) -> None:
        if piece is None:
            return
        text, spans, distractors = piece
        values = [text[d["start"]:d["end"]] for d in distractors]
        if text in self.texts or any(text.count(v) > 1 for v in values):
            self.failed["same text or value twice"] += 1
            return
        rec = record(kind, source, self.split, text, spans, distractors, len(self.out), ext, label_set)
        if rec is None:
            self.failed["not a valid record"] += 1
            return
        self.texts.add(text)
        self.out.append(rec)

    def lookalike(self, i: int):
        kinds = sorted(LOOKALIKES[self.words])
        kind = kinds[i % len(kinds)]
        value, (pre, suf) = value_for(kind, self.rng), self.rng.choice(LOOKALIKES[self.words][kind]).split("{X}")
        return (pre + value + suf, [], [{"start": len(pre), "end": len(pre) + len(value), "kind": KIND_TO_SPEC[kind]}]), kind

    def together(self, first, second):
        """Two pieces in one prompt; the added one comes last, sometimes first."""
        if self.rng.random() < 0.2:
            return join(second, "\n", first)
        return join(first, self.rng.choice(["\n", after(first[0])]), second)

    def build(self, sizes: dict[str, int]) -> list[dict]:
        chat = []
        for source, item in self.inserts:
            piece = self.filled(localise(item["text"]), item["slots"], source["id"])
            if piece:
                chat.append((source, piece))
                self.add("chat", source, piece, {})
        for source in self.documents[:sizes["document"]]:
            m = mask(source)
            self.add("document", source, self.filled(localise(m.text), {k: s.to_dict() for k, s in m.slots.items()}, source["id"]),
                     {}, source.get("label_set"))
        sentences = SENTENCES[self.words]
        for kind in ("direct", "direct_after_prompt"):
            for i in range(sizes[kind]):
                n = i % len(sentences)
                source = {"id": f"en-lk-sentence:{self.split}:{i}"} if kind == "direct" else self.prompt()
                piece = self.filled(*slots_of(sentences[n]), f"{kind}:{self.split}:{i}", simple=self.rng.random() < 0.6)
                if piece and kind == "direct_after_prompt":
                    piece = self.together((source["text"].strip(), [], []), piece)
                self.add(kind, source, piece, {"sentence": n})
        for i in range(sizes["lookalike"]):
            source, (look, kind) = self.prompt(), self.lookalike(i)
            self.add("lookalike", source, self.together((source["text"].strip(), [], []), look), {"distractor_kind": kind})
        for i in range(sizes["lookalike_in_pii"] if chat else 0):
            (source, piece), (look, kind) = chat[i % len(chat)], self.lookalike(i)
            self.add("lookalike_in_pii", source, self.together(piece, look), {"distractor_kind": kind})
        return self.out


def _pool(rows: list[dict]) -> dict[str, list[dict]]:
    """{split: records} in a fixed random order."""
    out = defaultdict(list)
    for r in sorted(rows, key=lambda r: _share(r["id"])):
        out[split_of(r["group"])].append(r)
    return out


def is_english(text: str) -> bool:
    """Mostly English letters and at least two of the most common English words."""
    letters = [c for c in text if c.isalpha()]
    common = {"the", "a", "an", "to", "of", "and", "in", "is", "for", "that", "with", "this", "my", "me", "you", "i", "it", "on", "what", "how"}
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.97 and \
        len(common & set(re.findall(r"[a-z]+", text.lower()))) >= 2


def with_names(folder: Path | None = None) -> dict[str, set[str]]:
    """{"train": source ids where a model found a name without a label, "held_out": the ones where it is a real name}"""
    folder = folder or data_root() / NAMES
    found = [r for f in sorted(folder.glob("names.*.jsonl")) for r in iter_jsonl(f)]
    return {"train": {r["id"] for r in found if r["names"]}, "held_out": {r["id"] for r in found if set(r["names"]) - NOT_NAMES},
            "searched": {r["id"] for r in found}}


def drop_near_copies(pools: list[dict[str, list[dict]]], sri_lankan: Path) -> dict[str, int]:
    """Takes train prompts out that are nearly the same as a held-out prompt, and held-out ones nearly the same as a prompt
    that a model has already been trained on. Prompts are compared in their English source form."""
    texts = {r["id"]: pieces(r) for p in pools for rows in p.values() for r in rows}
    used = {s: {key(r) for r in iter_jsonl(sri_lankan / f"{s}.jsonl")} for s in ("train", "dev", "test")}
    more = {}
    for f in ("nemotron_pii/train.jsonl", "nemotron_pii/test.jsonl", "wildchat/prompts.jsonl"):
        more.update((r["id"], pieces(r)) for r in iter_jsonl(sources_dir() / f) if any(r["id"] in u for u in used.values()))
    ours = {s: {r["id"] for p in pools for r in p.get(s, ())} for s in ("train", "dev", "test")}
    side = lambda s: {**{i: more[i] for i in used[s] if i in more}, **{i: texts[i] for i in ours[s]}}
    bad = set(near_copies({**side("dev"), **side("test")}, {i: texts[i] for i in ours["train"]}))
    trained = {i: more[i] for i in used["train"] if i in more}
    bad |= set(near_copies(trained, {i: texts[i] for s in ("dev", "test") for i in ours[s]}))
    bad |= set(near_copies({i: texts[i] for i in ours["test"]}, {i: texts[i] for i in ours["dev"]}))
    for p in pools:
        for s in p:
            p[s] = [r for r in p[s] if r["id"] not in bad]
    return {s: len(ours[s] & bad) for s in ours}


def sources(min_free: int = 20) -> tuple[list[dict], list[tuple[dict, dict]], list[dict]]:
    """(chat prompts without personal data, chat prompts with placeholders, documents)"""
    skip = excluded_sources()
    wild = {r["id"]: r for r in iter_jsonl(sources_dir("wildchat") / "prompts.jsonl")
            if r["id"] not in skip and "upstream_redacted" not in r["tags"] and len(r["text"]) <= MAX_CHARS and is_english(r["text"])}
    inserts = cached_inserts(wild, data_root() / "cache" / "llm_cache.sqlite")
    free = [r for i, r in wild.items() if i not in inserts and len(r["text"]) >= min_free and not has_identifier(r["text"])]
    documents = [r for f in ("train", "test") for r in iter_jsonl(sources_dir("nemotron_pii") / f"{f}.jsonl")
                 if r["spans"] and "has_unmapped_pii" not in r["tags"] and r["id"] not in skip and len(r["text"]) <= MAX_CHARS]
    return free, [(wild[i], x) for i, x in inserts.items()], documents


def candidates() -> tuple[dict[str, dict[str, list]], dict]:
    """The source prompts of every split with some to spare, before the search for names."""
    free, inserts, documents = sources()
    item = {r["id"]: x for r, x in inserts}
    pools = [_pool(free), _pool([r for r, _ in inserts]), _pool(documents)]
    need = {s: (n["direct_after_prompt"] + n["lookalike"], n["document"]) for s, n in SIZES.items()}
    pools[0] = {s: rows[:need[s][0] * 2] for s, rows in pools[0].items()}
    pools[2] = {s: rows[:need[s][1] * 5 // 4 + 50] for s, rows in pools[2].items()}
    gone = drop_near_copies(pools, data_root() / "splits" / "sri_lankan")
    return {s: {"prompts": pools[0][s], "inserts": [(r, item[r["id"]]) for r in pools[1][s]], "documents": pools[2][s]}
            for s in SIZES}, {"near_copies": gone, "chat_prompts_with_placeholders": len(inserts)}


def find_names(part: str, model: str, limit: float = 0.8, size: int = 48) -> dict:
    """Names that XLM-R finds and no label covers, for one share of the candidates. Every answer is saved at once, and
    prompts that any earlier run has answered are skipped, so a stopped search continues."""
    from ..ner.predict import Tagger
    k, n = map(int, part.split("/"))
    folder = data_root() / NAMES
    folder.mkdir(parents=True, exist_ok=True)
    todo = []
    for split, p in candidates()[0].items():
        b = Builder(split, [], [], [])
        todo += [(split, r["id"], r["text"], r["spans"]) for r in (*p["prompts"], *p["documents"])]
        for r, x in p["inserts"]:
            if piece := b.filled(localise(x["text"]), x["slots"], r["id"]):
                todo.append((split, r["id"], piece[0], piece[1]))
    done = {r["id"] for f in folder.glob("names.*.jsonl") for r in iter_jsonl(f)}
    todo = [t for t in sorted(todo, key=lambda t: len(t[2]))[k - 1::n] if t[1] not in done]
    tagger, named = Tagger.load(data_root() / "models" / model), 0
    with open(folder / f"names.{model}.part{k}of{n}.jsonl", "a", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(todo), size):
            rows = todo[i:i + size]
            for (split, source, text, spans), found in zip(rows, tagger.batch([t[2] for t in rows], 16)):
                hit = sorted({text[s["start"]:s["end"]] for s in found if s["label"] == "PERSON" and s["score"] >= limit
                              and not any(s["start"] < g["end"] and g["start"] < s["end"] for g in spans)})
                named += bool(hit)
                f.write(json.dumps({"id": source, "split": split, "names": hit}, ensure_ascii=False) + "\n")
            f.flush()
    return {"prompts": len(todo), "with_names": named}


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def build(out: Path | None = None, seed: int = 42) -> dict:
    out = out or data_root() / "splits" / "english_lk"
    pools, stats = candidates()
    named = with_names()
    if left := {r["id"] for p in pools.values() for r in (*p["prompts"], *p["documents"], *(r for r, _ in p["inserts"]))} - named["searched"]:
        raise SystemExit(f"{len(left)} prompts were not searched for names yet: run `names` first (see the top of this file)")
    for split, p in pools.items():
        skip = named["train" if split == "train" else "held_out"]
        stats[f"{SPLIT_FILE[split]}: prompts with a name left out"] = sum(
            r["id"] in skip for r in (*p["prompts"], *p["documents"], *(r for r, _ in p["inserts"])))
        p = {"prompts": [r for r in p["prompts"] if r["id"] not in skip], "documents": [r for r in p["documents"] if r["id"] not in skip],
             "inserts": [x for x in p["inserts"] if x[0]["id"] not in skip]}
        b = Builder(split, p["prompts"], p["inserts"], p["documents"], seed)
        rows = b.build(SIZES[split])
        _write(out / f"{SPLIT_FILE[split]}.jsonl", rows)
        stats[SPLIT_FILE[split]] = {"records": len(rows), **Counter(r["ext"]["mix"] for r in rows), "left_out": dict(b.failed)}
    write_manifest(out, dataset="splits/english_lk", config={"seed": seed, "sizes": SIZES, "stats": stats})
    return stats


def pick(rows: list[dict], n: int) -> list[dict]:
    """n records, always the same ones."""
    return sorted(rows, key=lambda r: _share("stage_a", r["id"]))[:n]


def mix(out: Path | None = None) -> dict:
    splits = data_root() / "splits"
    out = out or splits / "english_mix"
    read = lambda f: list(iter_jsonl(splits / f))
    train = {"sri_lankan": read("sri_lankan_mixed/train.jsonl"), "english_lk": read("english_lk/train.jsonl"),
             "english_pii": pick(read("english_pii/train.jsonl"), STAGE_A_PROMPTS)}
    validate = {"sri_lankan": read("sri_lankan_mixed/validate.jsonl"), "english_lk": read("english_lk/validate.jsonl"),
                "english_pii": pick(read("english_pii/validate.jsonl"), STAGE_A_VALIDATE)}
    held = {r["group"] for rows in validate.values() for r in rows}
    if both := held & {r["group"] for rows in train.values() for r in rows}:
        raise SystemExit(f"{len(both)} source prompts are in train and in validate: {sorted(both)[:3]}")
    stats = {}
    for name, parts in (("train", train), ("validate", validate)):
        _write(out / f"{name}.jsonl", [r for rows in parts.values() for r in rows])
        stats[name] = {k: len(v) for k, v in parts.items()}
    write_manifest(out, dataset="splits/english_mix", config={"stage_a_prompts": STAGE_A_PROMPTS, "stats": stats})
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["names", "build", "mix"])
    ap.add_argument("--part", default="1/1", help="names: share of the prompts, for example 1/3")
    ap.add_argument("--model", default="xlmr_b3", help="names: folder in data/models")
    args = ap.parse_args()
    print(json.dumps(find_names(args.part, args.model) if args.what == "names" else {"build": build, "mix": mix}[args.what](), indent=2))
    sys.exit(0)
