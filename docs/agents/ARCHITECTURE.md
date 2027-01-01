# Architecture

How the dataset pipeline is put together. For the record format itself see `docs/DATA_FORMAT.md`.

## The idea

Build Sri Lankan Sinhala/Tamil PII training data **from real, citable sources** instead of inventing text:
an LLM only translates, localises and code-mixes; every PII value is generated **in code** from official
format rules; spans are exact because code inserts the values. Each source record becomes **one** of six
language varieties, chosen by a stable hash of its id:

| Variety | Meaning |
|---|---|
| `si` / `ta` | Sinhala / Tamil in native script |
| `si-en` / `ta-en` | native script with English words mixed in |
| `si-rom` / `ta-rom` | Singlish / Tanglish: fully romanised, casual |

Default mix: 40% native, 30% mixed, 30% romanised (`--mix`).

## Data flow

```
sources (src/sources)                       values (src/sl_gen)
  Nemotron-PII  (English, spans)              personas: NIC ↔ DOB ↔ sex consistent,
  WildChat      (English prompts, no spans)   phones (TRCSL), names/places (resources/sl),
  Aya           (Sinhala/Tamil prompts)       addresses, emails (example.* domains), IPs
        │                                                 │
        ▼                                                 │
src/translate/pipeline.py  (per chunk of --chunk records) │
  1. mask.py     spans → {PERSON_1}, {PHONE_1} … (same value = same placeholder; "Jason" ↔ "Jason Lee" linked)
     insert      (no spans) LLM adds 1-4 placeholders where a user would put personal data, or says "not suitable"
  2. translate   English → si/ta, keep placeholders, localise foreign context (prompt translate_v2)
  3. codemix     si/ta → si-en, ta-en, si-rom, ta-rom using real style examples (prompt codemix_v1)
  4. fill.py     placeholders → persona values, spans recorded while building the string ◄──┘
        │        one persona per person entity; one script per person per record
        ▼
data/generated/sri_lankan/<source>/<variety>.jsonl   (+ rejected.jsonl with stage + reason)
        │
src/validate/checks.py  → data/validated/…   (schema, leftover placeholders, variety scripts, NIC/phone/email
        │                                     formats, code-mixing index, duplicates; keeps human verdicts)
src/validate/review_export.py → HTML sheet → human marks OK/fix/reject → CSV → review_import.py
        │
src/pii_data/split.py → data/splits/…  (80/10/10 by `group` = source record id; groups never cross splits)
```

Hard negatives (`src/sl_gen/negatives.py`): real PII-free sentences (Aya, NLPC code-mixed social text,
SinMix2Mono Singlish) + an agent-written clause containing a PII-looking but harmless number (12-digit
invoice number shaped like a NIC, 07X tracking number shaped like a phone…). Values go into `distractors[]`.

## L1 regex engine (`src/detect`)

The first detector layer. Free, offline, standard library only.

- `regex_engine.py` (2.0): `detect(text, min_score=0.5)` -> list of `Detection` (start, end, label, subtype, value, score,
  rule, reasons, decoded); `mask(text)`. Each rule is pattern -> validator -> context: NICs need a possible day code,
  phones follow the number plan, cards need a network range and Luhn, IPs go through `ipaddress` (private, netmask
  and loopback addresses are ignored), plates need a province code or a vehicle word. A rejected candidate does not hide
  the value after it (`_scan`). `reasons` feeds the warnings (L3); `decoded` is personal data and must not be logged.
- `cues.py`: English, romanised, Sinhala and Tamil words. `near` confirms a number; `named` contradicts it and needs the
  word to name that number directly. Agent-written Sinhala/Tamil: needs native review.
- `evaluate.py`: exact-match scores per type and variety, false positives on hard negatives, latency.
- `score` is hand-set, not a probability: >= 0.9 distinctive format or supporting word, 0.5-0.9 format fits, < 0.5 a word
  says it is something else. The merger should call `detect(text, 0)` and ask XLM-R about NIC/PHONE below 0.9, because
  10- and 12-digit numbers are also invoice and tracking numbers (DECISIONS 2026-12-15).

## L2 detector: XLM-R (`src/ner`)

Token classifier for the 12 `XLMR_LABELS` (BIO, 25 classes) on `FacebookAI/xlm-roberta-base`.

- `data.py`: character spans <-> token labels. Every subword is labelled (endings are written onto values); windows of
  384 tokens overlapping by 96; punctuation glued to digits ("3.") is ignored when labelling and trimmed from predictions.
  Highest reachable recall after tokenising: 99.65% on train, 99.59% on validate.
- `english.py`: stage A data, AI4Privacy English -> `splits/english_pii/` (35,153 train / 1,912 validate). Drops the
  English originals of every Sri Lankan validate/test record.
- `train.py`: plain PyTorch loop; exact-span F1 on validate after each epoch picks `best/`; `last/` resumes a stopped
  run; `--fraction` gives nested subsets for the learning curve. Refuses a test file.
- `predict.py`: `Tagger` (text -> spans with scores), entity-level report, hard-negative rate, latency.
- `pack.py` + `notebooks/04_xlmr_training.ipynb`: training on a Colab GPU.
- `src/sl_gen/mixed.py` puts PII and look-alike numbers into the same prompts (`splits/sri_lankan_mixed/`); `shortcut.py` checks
  whether a model reads the words around a number or only the style of the prompt.
- `src/sl_gen/english_lk.py` writes English prompts with Sri Lankan details (`splits/english_lk/`) and joins them with all Sri Lankan training
  prompts and 8,000 stage A prompts (`splits/english_mix/`, the training file of `xlmr_b4`). No LLM calls.
- `errors.py` explains mistakes from saved predictions: wrong edges, wrong type, look-alike, not labelled; also word- and
  prompt-level accuracy and false-flag rate.

## Detection service (`backend/app.py`, API 1.2)

Loads `Detector` once and answers `GET /health` and `POST /detect` on 127.0.0.1:8765. The answer is `warn(...)` plus `items[].mask`, `masked`,
`complete`, `note` and `ms`. The extension can mask only some values itself: replace `items[].spans` by `items[].mask`.
- **Offsets are UTF-16 units of the text as typed** (`utf16`, `find`). The layers get NFC text; the offsets are brought back afterwards.
- One detection at a time (lock): the tokenizer is not safe for two threads.
- Refuses website origins (403), other host names (400) and more than 20,000 characters (413). A content script has the origin of the website, so
  **the extension must call from its service worker**.
- Never logs text; errors name only the kind of error. No `/docs` page, because it loads code from the internet.
- `language` (`en`, `si`, `ta`) is the language of the warning, not of the message. It never changes detection, levels or masks.
- `complete: false` and a `note` when it runs with `--regex-only`. Without a model and without that flag it does not start.

## Languages of the warning

- Whole sentences are translated, then `{1}` and `{2}` are filled in (`say` in `warn.py`, `PII.t` in `core.js`). A missing text falls back to English.
- Sentences of `warn.py`: `resources/warnings/si.json`, `ta.json`; the key is the English sentence, so a changed English sentence needs its key changed
  too (`tests/test_warn.py` fails otherwise). Texts of the window: `chrome-extension/texts.js`. Place names in area codes stay in English letters.
- `review` in `si.json` / `ta.json` covers both files: `needs_review` until a native speaker has read all 127 texts (`src/validate/warning_texts.py`).

## SHAP on request (`src/detect/explain.py` 1.0)

`POST /explain` {text, start}, behind the button "Which words mattered?" in the warning. Never part of the normal check: it takes 2 to 6 seconds.
- Players: the value itself and the 10 nearest words; the model reads 12 words on each side. A hidden player becomes `<mask>`.
- Explained number: P(B-type) + P(I-type), mean over the tokens of the value. Shares add up to score minus "nothing visible".
- `shap.PermutationExplainer`, 3 rounds, fixed seed. Only for answers with XLM-R (`items[].explainable`); a rule is its own reason.
- The lock is taken per batch, so a normal check can go in between.

## Chrome extension (`chrome-extension/`, 0.5.0)

| File | Job |
|---|---|
| `content.js` | Holds a message (Enter, send button, form submit: capture on window at document_start), asks for the check, repeats the same action when the text may go |
| `live.js` | Marks values in the box while typing; a small popup under the mouse, and on a click the reasons and the options (mask it, keep it, mask all) |
| `dialog.js` | The warning window (long texts, errors), in a closed shadow root, built without HTML strings; only real clicks count |
| `core.js` | Mask and text functions without page state, changing the box as if typed (`replace`); `read` maps a rich-text box to text and back |
| `background.js` | The only part that talks to the service |
| `texts.js` | Every text of the window and the popup in English, Sinhala and Tamil |
| `popup.*` | Is the service running? The language of the warnings |

- Permissions: `http://127.0.0.1:8765`, and `storage` for the chosen language, the only thing it stores. Works on `https://chatgpt.com` only.
- **Marks while typing** (`live.js`): checked 400 ms after the last key, up to 2,000 characters (longer texts take seconds and would delay the check
  before sending). Drawn over the box in a closed shadow root; the box is only changed when the user masks. Between two checks the marks follow the text (`PII.follow`).
  A text field gives no word positions, so a hidden copy with the same font does. Hidden where something of the page lies over them. If the check fails
  there are no marks: the check before sending does not depend on them.
- **When a message goes** (`review` in `content.js`): it is always checked again. Every value was marked for 1 s or kept by the user (`PIILive.seen`):
  it goes at once. Otherwise it is held once, with the marks and a note. Over 2,000 characters: the window. What was seen is forgotten after each message.
- **Never sends silently**: service off, text over 20,000 characters or an error -> the user decides. After masking it is only sent if the box holds
  exactly the masked text (`replace`); otherwise the masked text is shown for copying.
- An accepted text may go for 5 seconds, because one Enter can lead to a click and a submit.
- Ticked at first: everything, except when only names, places or IP addresses were found (a famous name); then "Send as it is" is the main button.
- Not covered: attached files (ChatGPT may turn a long paste into one), voice, images, editing an old message with Enter (its Send button is covered),
  other languages of the ChatGPT page for buttons that are only known by the label "Send".

## Merger of L1 and L2 (`src/detect/merge.py`)

`Detector.load("data/models/xlmr_b3")(text)` -> list of `Detection` over all 14 types, ordered, never overlapping, with `layer` ("L1", "L2",
"L1+L2") and `reasons` for the warnings (L3). Without a model it returns the L1 result. Rules per type:

- EMAIL, CREDIT_CARD, VEHICLE_NUMBER: L1 decides. NIC, PHONE: L1 with a supporting word, else XLM-R must agree. IP_ADDRESS: XLM-R must agree.
- BANK_ACCOUNT: XLM-R >= .5 with a word such as "account" near, >= .99 without, at most 15 digits. PASSWORD: >= .5 with a password word near.
  Since engine 2.1 / merger 1.1 regex also finds simple passwords (letters and digits) named by a password word; XLM-R's edges win where it finds the whole one.
- All other types: XLM-R >= .85. An XLM-R answer of NIC, PHONE or EMAIL without a valid format is dropped.
- `evaluate_merge.py` scores regex, XLM-R (limit .9) and the merger from saved predictions; it has no option for the test split.
- `compare_models.py`: old against new XLM-R inside the whole detector on validate prompts, with a rule that was fixed before the training.
- `ablation.py`: the configurations of the methodology chapter on five sets of prompts, with bootstrap intervals and paired tests, from saved answers.
  It stops when its scores are not those of the final test. Merger 1.0: the password rule is left out.

## LLM layer (`src/llm`)

- `get_llm(role)` builds an `LLM` from `configs/llm.toml`: provider adapter + rate limiter + retry (429/5xx/timeouts
  only) + SQLite response cache + JSONL call log. `--dry-run` swaps in `mock.py`.
- Providers: `vertex` (google-genai on Vertex AI; ADC or express key; **Flex PayGo** via headers when a role sets
  `service_tier = "flex"`, served tier logged as `traffic_type`), `gemini` (AI Studio, `v1beta`), `deepseek` and
  `openrouter` (OpenAI-compatible).
- Roles in use: translator, codemixer, inserter, transliterator → `vertex:gemini-3.5-flash` (thinking off, Flex);
  judge → `vertex:gemini-3.5-flash-lite` (Flex). Judge must differ from generating models (checked on load).
- `prompts.py`: prompt files with front matter; variables use `{{double braces}}` so `{PERSON_1}` passes through.
- `steps.py` (in translate) sends items in batches, validates every answer (placeholders preserved, scripts
  correct), retries failures one at a time with a different cache salt, then rejects with a reason.
- `cost.py` prices the call log per model and per served tier; `pipeline.py` refuses to start / stops between
  chunks below `--min-budget` (default $1).

## Sources and licences

| Source | Use | Licence |
|---|---|---|
| nvidia/Nemotron-PII | English text with spans (main volume); unmapped identifier types → tagged and skipped; URLs treated as non-PII | CC BY 4.0 |
| allenai/WildChat-1M | real first-turn chatbot prompts; placeholders inserted | ODC-BY |
| CohereLabs/aya_dataset (sin, tam) | native prompts; personal-task filter | Apache-2.0 |
| suralk/multiNER | parallel en/si/ta human NER (PER→PERSON, LOC→LOCATION); external test set | CC0-1.0 (repo) |
| SinMix2Mono, Programmer-RD-AI triplets, NLPC-UOM code-mixed | code-mixing style examples and references | CC BY 4.0 / MIT / MIT |
| FLORES+ devtest | translator benchmark only | CC BY-SA 4.0 (gated) |
| Wikidata | Sri Lankan given/family names, 3,035 settlements | CC0 |

Sri Lankan formats: NIC (DRP: old 9 digits + V/X, new 12 digits, day-of-year with fixed 29 Feb, +500 for women;
check digit random, documented as synthetic), phones (TRCSL mobile prefixes 070–078, landline area codes).

## Storage layout (`PII_DATA_ROOT`)

`src/common/paths.py`: `PII_DATA_ROOT` env → `/content/drive/MyDrive/PII_Project` when mounted in Colab →
`./data`. Sub-folders: `sources/`, `generated/sri_lankan/`, `validated/`, `review/`, `splits/`, `results/`,
`logs/llm_calls.jsonl`, `cache/llm_cache.sqlite` (`PII_CACHE_DIR` overrides; on Colab the cache lives on local
disk and is copied to Drive every 5 minutes by `src/common/colab.py`).

## Tests

`tests/test_*.py` (294 tests, offline; `test_ner.py` is skipped without torch): record format, LLM layer (mock), benchmark, importers, Sri Lankan values,
translation engine, validation/splits/negatives, L1 regex engine. Run with the venv Python; pytest is not installed.
