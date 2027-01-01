# Status (last updated 2026-12-31)

Update this file whenever a meaningful step finishes. Numbers below are exact unless marked "estimate".

## Phase plan

| # | Step | State |
|---|---|---|
| 0 | v1 record format, JSON Schema, validator (`docs/DATA_FORMAT.md`, spec 1.1) | done |
| 1 | LLM client layer (Vertex/Gemini, DeepSeek, OpenRouter, mock), cache, retry, Flex tier, cost report | done |
| 2 | Translator benchmark on FLORES+ (chose `vertex:gemini-3.5-flash`, thinking off) | done |
| 3 | Source importers (Nemotron-PII, WildChat, Aya, multiNER, code-mix pools, FLORES) | done |
| 4 | Sri Lankan values: NIC/DOB/sex-consistent personas, phones, names, 3,035 places | done; resources partly unreviewed |
| 5 | Placeholder-translation engine (mask/insert → translate → code-mix → fill), chunked writing | done |
| 6 | Pilot (62 records) + human review | done |
| 7 | Checks, splits, hard negatives, review sheet export/import | done; **LLM judge not built** |
| 8 | Stage 1 (~1,000 records, local) + human review | done |
| 9 | Stage 2 on Colab (Nemotron + WildChat + Aya), merged locally | **done** — Sri Lankan dataset complete (see "Dataset assessment") |
| 10 | AI4Privacy: XLM-R stage A training data, and 937 prompts translated through the same engine (run 2) | done |
| 11 | XLM-R training, stages A and B | **done**: `xlmr_b3` with score limit 0.9, validate F1 .958 on its 12 types. Stage A alone is scored (11d). **`xlmr_b4` (English mixed in) is prepared, not trained.** Learning curve, and training without stage A, not started |
| 11a | L1 regex engine (`src/detect`, engine 2.0) | **done**, rebuilt after review, versions 1.0 and 2.0 both reported; cue words need native review |
| 11b | Merger of L1 and L2 (`src/detect/merge.py` 1.0, in the app 1.1) | **done**, tuned on validate: F1 .963, mixed .973; test .963, mixed .971 |
| 11c | Comparison with Presidio, spaCy, GLiNER | **done on validate** (F1 .319, .105, .658) and on test (.312, .104, .664; ours .963) |
| 11d | Ablation of the methodology chapter (`src/detect/ablation.py`) | **done**, configurations 1 to 7; 8 (implicit PII) is not built (section "Ablation") |
| 12 | Label set v2 (BANK_ACCOUNT, CREDIT_CARD, VEHICLE_NUMBER): code, tests, re-import, DeepSeek run, checks, splits | **done**; 1,974 v2 records **not human-reviewed yet** (sheet `data/review/v2_types.html`) |
| 13 | Human check of the test labels, freeze, one final test score | answers applied 2026-12-30 (216 of 2,930 test prompts human-checked, with labels shown); **frozen and scored once: F1 .963** (section "Final test score") |
| 14 | Faster inference without a GPU (target p95 under 200 ms) | **set aside by the user** (a typical check is hardly noticeable); p95 now 270 to 530 ms |
| 15 | Explained warnings and masking (L3, `src/detect/warn.py` 1.1) | **done** in English, Sinhala and Tamil; the Sinhala and Tamil texts are **needs_review** (section "Warnings in Sinhala and Tamil") |
| 15a | SHAP: on a click in the app, and a study on validate | **done** |
| 16 | FastAPI backend (`backend/app.py`, API 1.2) | **done** |
| 16a | Chrome extension (`chrome-extension/` 0.5.0, chatgpt.com only) | **done**, with options at the marks; tested on test pages; the user reports that 0.5.0 works on the real ChatGPT |
| 17 | User study; implicit PII (build it or name it as future work) | not started, not decided |

## Final English test score and second overfitting check, 2026-12-31

- **English prompts with Sri Lankan details, test part, scored once with `xlmr_b3` and merger 1.1: F1 .960** (95% interval .953 to .967; P .957, R .963; macro .931;
  1,679 prompts, 3,469 values, 42 missed completely). Regex alone .542, XLM-R alone .931. `data/results/test/final_english.json`, written once; the file is locked
  (`splits/english_lk/test_freeze.json`). Validate had .958.
- NIC .983, PHONE .980, PERSON .991, EMAIL 1.000. Weak: BANK_ACCOUNT .704 (44 wrong), ADDRESS .830, LOCATION .846, ID_NUMBER .870, PASSWORD .897.
  Prompts with only a look-alike number: 44 of 300 flagged (14.7%).
- **Overfitting** (whole detector, merger 1.1, `data/results/overfit_xlmr_b3.json`): 1,000 random train prompts F1 .992, validate .963, test .963. Gap 2.9 points. The splits hold
  other shares of each source, so like with like: Nemotron .994 / .979 / .981 (gap 1.3), WildChat .992 (56 prompts only) / .942 / .953 (gap 3.9). Clean prompts flagged: 0 of 176
  in train, 28 of 865 in test. Mild overfitting; validate and test agree, so the choices on validate did not overfit it.
  For this check test and test_mixed were read again with merger 1.1: F1 .963 and .971, the same as the official score with 1.0.
- `xlmr_b3` stays the final model; training `xlmr_b4` is set aside. If it is trained later, the English test part is no longer unused: say so.

## English prompts with Sri Lankan details, and `xlmr_b4`, 2026-12-31

- **New set `data/splits/english_lk`** (`src/sl_gen/english_lk.py`, no paid calls): 5,306 train / 1,155 validate / 1,679 test prompts, fully English, with NICs, local phones,
  names and addresses. Real chat prompts (WildChat, placeholders from the paid runs), Nemotron documents, short sentences, look-alike numbers. The sentences and
  look-alike wordings were written by the agent.
- **`xlmr_b3` is already good at it. Whole detector (merger 1.1), validate: F1 .958** (P .955, R .962); regex alone .544, XLM-R alone .931. The English-only model
  `xlmr_a` in its place: .688. So the low English score of the ablation (.784) is about foreign ID and phone formats, not about English as a language.
- Weak in English: **30 of 200 prompts with only a look-alike number are flagged** (15%), mostly as BANK_ACCOUNT (36 wrong, F1 .667); driving licences 6 of 7 missed;
  ADDRESS .834 and LOCATION .872 (edges, when the city is a value of its own).
- The test part was scored once, see the section above (sha256 86bcec13...).
- **`xlmr_b4` is prepared, not trained:** all 17,114 Sri Lankan prompts + 5,306 `english_lk` + 8,000 stage A prompts (`splits/english_mix`), from stage A, 5 epochs.
  Notebook section 6; zip `data/export/ner_training.zip` (38.6 MB). The new English sentences also hold simple passwords.
- After training: put the four answer files into `data/results/ner/predictions/`, then `python -m src.detect.compare_models xlmr_b3 xlmr_b4`. The rule is in DECISIONS.
- Checked: no source prompt or text shared between the new train part and any validate or test set; all records valid; 294 tests; test files as frozen.

## Ablation, 2026-12-31

F1, exact start, end and type; NIC and other IDs count as one type. `data/results/test/ablation.json`, page `data/results/report/5_ablation.html` (.png).

| Configuration | English (1,912) | NIC + phone | Code-mixed + romanised (1,684) | Test (2,930) | test_mixed (1,200) |
|---|---:|---:|---:|---:|---:|
| 1 Presidio | .360 | .616 | .300 | .312 | .341 |
| 2 spaCy | .075 | .000 | .143 | .104 | .096 |
| 3 Regex | .269 | .849 | .502 | .498 | .599 |
| 4 XLM-R, English only (stage A) | **.961** | .447 | .539 | .539 | .541 |
| 5 XLM-R, stages A and B | .801 | .995 | .927 | .930 | .941 |
| 6 GLiNER | .523 | .822 | .659 | .664 | .675 |
| 7 Regex + XLM-R + GLiNER | .796 | .995 | .951 | .953 | .963 |
| Regex + XLM-R (used) | .784 | **.995** | **.963** | **.963** | **.971** |

- **Sri Lankan data adds .391 F1** to XLM-R on test (.539 -> .930). The hybrid adds .033 to XLM-R alone, and GLiNER on top takes .010 away. 38 of 40 paired
  differences are significant (10,000 rounds, Holm); not for NIC + phone: hybrid against XLM-R alone (+.001) and against configuration 7 (+.001).
- **The price is English:** stage B lowers XLM-R from .961 to .801 on English prompts, mostly foreign social security, licence and national ID numbers (1,491 of
  2,493 ID numbers lost). The hybrid loses another .017: it drops phones that the regex layer has no format for (228 that XLM-R had right, of 485; the rules know Sri Lankan
  numbers and foreign ones with + or 00), and IDs that XLM-R calls NIC (111). Say it in the thesis. Nothing was changed because of it.
- Limits: tools from train; stage A .95 and GLiNER inside 7 .99, both chosen on validate. Six systems give exactly the saved test scores, or the script stops.
- The English prompts are the validate split of stage A, not a test split. Stage A had one epoch, so nothing was chosen on them. They come from the same generator as
  its training data, which favours configuration 4.
- 5 against 4 also differs in more than the language: 5 saw five more epochs, and mixed prompts with look-alikes. Stage B without stage A was not trained.
- `xlmr_a` is now on the PC (`data/models/xlmr_a`); its answers repeat Colab's F1 (.957).

## Options at the marks instead of a window after send, 2026-12-31

- The user's idea: the mark is the place to decide. Mouse over a mark: small popup. Click on the mark or the popup: reasons, SHAP button,
  **Mask it / Keep it / Mask all**. Send opens no window any more when the marks were on the screen for a second.
- Sent sooner than that (typed fast, or a value out of view): the message is held once with a short note and the marks; the next send goes.
  Texts over 2,000 characters have no marks and still get the window; so do errors ("not checked").
- Found on the way and fixed: the password rule took the mask `[PASSWORD_1]` for a password. The extension leaves masks out (`PII.unmasked`); the
  service itself still reports them. Model, rules and scores did not change.
- 5 new texts per language, so 127 to check (**needs_review**); the check pages were made again. An answer from an old page (122 texts) can still be
  put in, but does not count as a complete check.
- 276 tests; 35 browser tests. Not covered: the options cannot be reached with the keyboard alone.

## Marks while typing, 2026-12-30

- Asked for by the user: values are marked in the message box while typing, and the mouse over a mark shows value, level and one sentence, in the
  chosen language. No new texts. Red = stop, orange = careful, dotted blue = notice. Up to 2,000 characters.
- The text now goes to the local service while typing too, not only before sending. It still never leaves the PC and is not logged.
- The model, rules and masks did not change, so the final test score stays valid. Tested on test pages, and seen working on the real ChatGPT page (user's screenshot, 0.4.0).

## Two mistakes the user found on the real page, 2026-12-30

- **Simple passwords were missed** ("my password is 123456"). Every PASSWORD in train, validate and test holds a symbol (1,351 / 185 / 200 values;
  test_mixed 70), so the model never saw a simple one. **The PASSWORD score of validate and test only holds for passwords with symbols: say so in the thesis.**
- **Fixed with a rule** (engine 2.1, merger 1.1): letters and digits, at least one digit, 4 or more characters, right after a password word. Results:
  - made-up prompts, written before the rule by the same author (`resources/checks/passwords.json`, Sinhala and Tamil **needs_review**): 0 of 40 -> 40 of 40;
    0 false alarms in 29 prompts without a password. Not found, on purpose: letters only (0 of 6) and the password before the word (0 of 6)
  - validate and validate_mixed: the same as merger 1.0 (F1 .963 and .973, clean prompts flagged 21/549 and 9/240)
  - AI4Privacy English, train and validate part (not written by us): the rule alone finds 57 of 107 simple passwords; most others have no password word before them
- **The final test score (F1 .963) belongs to merger 1.0 and was not made again.** The app now runs 1.1: report it apart.
- **"my reference number is <12 digits>" is still flagged as a bank account** (score .99); order and booking numbers are not. "reference" is a held-out
  look-alike word, so it must not go into a cue list. A known limitation; the user can untick it.

## Warnings in Sinhala and Tamil, 2026-12-30

- 127 texts per language (122 at first), written by the agent, **not yet checked by a native speaker** (`needs_review`). Check pages:
  `data/review/warning_texts/sinhala_texts_check.html` and `tamil_texts_check.html`; answers go in with `src.validate.warning_texts apply`.
- The language is chosen in the small window of the extension; English is the default. Only words change: detection, levels and masks are the same,
  so the final test score stays valid.
- Checked: English warnings are the same as before on all validate prompts (one reason, "part of a longer number", now has a plain sentence);
  271 tests; 20 of 20 browser tests, one of them goes through all three languages. Not tried on the real ChatGPT page.

## Data that exists

### On the user's PC (`./data`, not in git)
| Set | Records | Review status |
|---|---:|---|
| `generated/sri_lankan/nemotron` | 2,707 | 74 human_verified, 2,596 auto_passed, 37 auto_failed (low code-mixing) |
| `generated/sri_lankan/wildchat` | 600 | 34 human_verified, 564 auto_passed, 2 auto_failed |
| `generated/sri_lankan/aya` | 32 | 10 human_verified, 21 auto_passed, 1 auto_failed |
| `generated/sri_lankan/negatives` (hard negatives) | 2,165 | 19 human_verified, 2,144 auto_passed, 2 auto_failed |
| `generated/sri_lankan/nemotron` (label set v2 part) | 1,974 | 1,926 auto_passed, 48 auto_failed (low code-mixing); unreviewed |
| `generated/sri_lankan/negatives_v2` | 600 | v2 look-alikes (150 each si, ta, si-en, si-rom); unreviewed |
| `splits/sri_lankan` | 7,759 | train 6,192 / dev 778 / test 789 (by group; 319 auto_failed dropped: low code-mixing, foreign context, "loan card"). Pre-v2 splits backed up in `data/backup_pre_v2_20261120/splits` |
| `splits/multiner` | 11,508 | all test (external) |
| `sources/` | Nemotron 5k-per-split sample, WildChat 1 shard, Aya, multiNER, code-mix, FLORES | — |

**Merged 2026-11-20:** the Colab stage-2 output (`data.tar.gz`, 3,814 records) was merged into the local set
(2,603). 912 ids existed in both (same source record + variety; 311 of them re-translated with different text):
the local record was kept so human verdicts survive. 1 Aya hard negative was a masked-text duplicate and was
dropped. Result: 5,504 records, no duplicate ids, no duplicate text; all files pass the validator.
Pre-merge backup: `data/backup_pre_merge_20261120/`. The 2,901 new records are not human-reviewed yet.

All 137 human-reviewed records were accepted by one reviewer (pseudonym `a1`), no issues flagged.
Review CSVs: `data/review/review_20261120T1006_a1.csv`, `review_20261120T1046_a1.csv`.

### On Google Drive (`MyDrive/PII_Project/`, used by Colab)
- Everything above (uploaded once as `pii_project_upload.zip`, unpacked by the notebook; renamed `.done`).
- Full imports: **Nemotron 87,498 records** (43,435 train + 44,063 test), **WildChat 4,537 English prompts**
  (3 shards; no Sinhala/Tamil prompts in them).
- Possibly the Nemotron stage-2 output (see below).

## Label set v2 (2026-11-20)

- Code: `record.py` v2 + `LABEL_INFO` + `training_label()`; generators `src/sl_gen/bank.py`, `card.py`,
  `vehicle.py`; `resources/sl/banks.csv` (**Sinhala/Tamil bank names need native review**); Nemotron mapping;
  fill 1.2; pipeline `--labels` / `--models`; per-provider budgets in `cost.py`; checks `card_luhn`,
  `vehicle_format`, `bank_account_format`; review export `--labels`; `negatives --v2` (**new clause wording
  needs native review**). Spec 1.2. Tests: 98 (20 new), all pass.
- Existing data untouched: refill dry run on `generated/sri_lankan` = 3,221 unchanged, 118 human-reviewed kept.
- Local Nemotron source re-imported with the v2 mapping (`--limit 30000`, 49,108 records). Backup of the old
  sample: `data/backup_pre_v2_20261120/sources/nemotron_pii`. Usable records containing a v2 type: **5,239**
  (cards 2,222, vehicles 2,184, accounts 1,362). All 2,160 old clean sources are still present.
- Dry run (scratch data root, 60 records, all six varieties): 0 rejected; every v2 span passes its check.
- **Drive/Colab still has the v1 import and none of the v2 records.** The v2 data exists only on this PC.
  Before a Colab v2 run, re-import there: `python -m src.sources.run nemotron --limit 30000 --max-chars 1500`.
- **Paid run done 2026-11-20 (DeepSeek `deepseek-flash`, thinking disabled, off-peak):**
  - 6-record smoke run with thinking ON (default): ~2,500 output tokens/record. Thinking is now disabled
    via `role_extra` in `configs/llm.toml`: ~780 in + ~700 out tokens/record.
  - Main run `--new 1989`: 1,963 written, 26 rejected (24 code-mix, 2 translate), 29 min. Total v2 records 1,974.
  - Cost: report estimate $1.67 (peak price); **actual DeepSeek charge $0.75** (balance $2.69 → $1.94, off-peak).
    DeepSeek balance left: **$1.94**. Google credit untouched (≈ $10.14).
- v2 records: CREDIT_CARD/NUMBER 703, CREDIT_CARD/CVV 314, VEHICLE_NUMBER/PLATE 620, VEHICLE_NUMBER/CHASSIS 727,
  BANK_ACCOUNT 488 (records containing each). All `card_luhn`, `vehicle_format`, `bank_account_format` checks pass.
  48 v2 records failed only the code-mixing index (`cmi`).
- Checks + validator: 8,078 validated records, all files valid; 137 human verdicts kept. Splits re-made:
  every old record kept its split and text; 0 groups cross splits; 0 duplicate texts.
- **Seen in the smoke sample:** Singlish sometimes renders "credit/debit card" as "loan/debit card" (ණය = loan/credit).
- **Cleanup 2026-11-21 (no LLM):** two new checks in `checks.py`. `localised` (Nemotron-derived records only: USA,
  US states, SSN, `$` amounts, US nationalities left outside PII values) flagged 217; `card_term` ("loan/debit
  card" in mixed/romanised text) flagged 14. They are auto_failed and out of the splits; a human pass overrides
  them (1 human-verified record kept). Native-script US names (e.g. ඇමරිකා) are not detected yet.
- **Gaps left (whole dataset):** no hard negatives for `ta-en`/`ta-rom` (no real Tamil-English base corpus yet);
  only 12% of PII records are real prompts (WildChat/Aya), the rest Nemotron documents; human review is
  being organised by the user with native speakers.
- **Next:** the user reviews `data/review/v2_types.html` (48 records, 8 per variety) → `review_import`; review the
  agent-written Sinhala/Tamil in `resources/sl/banks.csv` and the `CLAUSES_V2` wording in `src/sl_gen/negatives.py`.

## Open situation: Colab Nemotron stage-2 run

- Started in Colab with `--source nemotron --new 2500 --batch-size 6 --workers 8` using the **old all-at-once
  code** (records are written only when the whole run finishes). Budget check passed at $10.13 remaining;
  261 stage-1 records were correctly skipped.
- After ~37 minutes the browser page lost its connection ("Resuming execution"). The user confirmed the old
  Colab session still existed; whether the job finished is **unknown**.
- Its paid model answers are in the API cache, which the notebook copies to Drive every 5 minutes, and every
  call is in `MyDrive/PII_Project/logs/llm_calls.jsonl`.

**How to find out:** in Colab (or by looking at Drive), count lines in
`MyDrive/PII_Project/generated/sri_lankan/nemotron/*.jsonl` (excluding `rejected.jsonl`). Stage 1 left 885;
a finished stage 2 adds up to ~2,450 more. Then run `python -m src.llm.cost` with `PII_DATA_ROOT` pointing at Drive.

**If it did not finish:** re-run the notebook's setup cells and the Nemotron cell **as it is now**
(`NEMOTRON_CHUNK = 0`). With chunk 0 the batches are identical to the interrupted run, so cached answers are
reused for free; only the unfinished part is paid. Do not use chunking for this particular resume.

## Budget

- DeepSeek (separate prepaid balance, `[budget.providers.deepseek]`): **$1.94** left after the v2 run (2026-11-20).
- Credit: **$17.37** Google Developer Program credits on the project's billing account (expire Aug/Sep 2027).
- Spent before stage 2 (call log, list price): **$7.23**; remaining then **$10.14**.
- Stage 2 Nemotron estimate: **≈ $5.30** (Flex tier ≈ $2.10 per 1,000 records). Actual: check the Drive call log.
- Planned WildChat (~900 records) ≈ $3.00 and Aya ≈ $0.10 would leave ≈ $1.70. The pipeline refuses to start
  (and stops between chunks) below $1 estimated remaining.
- The Billing console is the authority; the cost report is an estimate from token counts at list prices
  (`[pricing]` in `configs/llm.toml`). DeepSeek has no credit left (402); Gemini AI Studio key is free tier
  (20 requests/day/model) and not usable for runs.

## L1 regex engine, 2026-12-15

Reports: `data/results/l1_regex_{v1,v2}_{train,validate,test,multiner}.json`. Exact span + type match.
**Engine 2.0 (current)** is a rebuild after a code review found inputs that 1.0 missed or got wrong.

| Test type | 1.0 P / R / F1 | 2.0 P / R / F1 | gold |
|---|---|---|---|
| NIC | .718 / .986 / .831 | .722 / .986 / .833 | 284 |
| PHONE | .752 / 1.000 / .858 | .752 / 1.000 / .858 | 596 |
| EMAIL | .992 / 1.000 / .996 | .992 / 1.000 / .996 | 895 |
| IP_ADDRESS | .994 / 1.000 / .997 | .994 / 1.000 / .997 | 168 |
| CREDIT_CARD | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 140 |
| PLATE | .989 / .989 / .989 | 1.000 / .966 / .983 | 87 |
| CVV | 1.000 / .905 / .950 | 1.000 / .921 / .959 | 63 |
| CHASSIS | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 102 |
| **micro** | .880 / .995 / .934 | .881 / .995 / .935 | 2,335 |
| hard negatives flagged | 308 of 971 (31.7%) | 305 of 971 (31.4%) | |

- **How to read it:** the split scores are practically unchanged. The gain is on inputs the dataset does not contain:
  card followed by a CVV, `cvv:123`, a phone after another number, "my order is late, call 077...", values in links,
  more ways to write phones and NICs, invisible characters, very long inputs. `tests/test_detect.py` covers them.
- **Scoring history (state in the thesis):** 1.0 was scored on validate/test, then again after 7 records were removed.
  2.0 was changed using train and the review's own examples only, frozen, then scored once. So the test split has
  been used for two engine versions.
- **Main weakness, not fixed:** look-alike numbers with held-out wordings. Test: tracking numbers shaped like phones
  195/195, invoice numbers shaped like NICs 108/166, receipts 2/111, every other kind 0. Validate 165/609 (27.1%).
  Report the rate per kind: the average depends on the mix of kinds.
- Operating points on test: PII records only P .997 / R .995. Only score >= 0.9 for NIC/PHONE: P .996 / R .946,
  2 of 971 hard negatives. The merger + XLM-R should decide the unconfirmed ones.
- Costs of 2.0: confirmed-only recall fell (.951 -> .946; a bare "id" no longer confirms a NIC), test plates 86 -> 84 of
  87, and latency rose to a median of 0.8-1.2 ms, p95 about 3 ms.
- New Sinhala/Tamil cue words in `cues.py` (car, bus, bike, lorry, van, plate and others) **need native review**.
- **Limits to state in the thesis:** values are synthetic and generated from the same format rules the engine
  checks, so recall means recall on our own formats; train scores for hard negatives only show fit to known wordings;
  hard-negative base texts were filtered with L1 itself, so they cannot show L1 errors on real social text.
- **Data issue fixed:** 7 records (6 train, 1 test) were removed on 2026-12-15 because their public source text held
  what looks like a real person's identifier: 5 hard negatives with phone numbers, 1 with a referral link (name +
  number), 1 WildChat record with part of an email address. They were removed, not labelled.
  Limit: the scan finds phones, NICs, emails and cards, **not names**; public social posts may still mention people. Splits are now **11,318 / 2,304 / 2,934**; all gates met; no other record changed.
  The ids are in `configs/excluded_sources.txt`; the generators skip them, and `negatives.make` now refuses any base
  text in which L1 finds a phone, ID, email or card. Scores above are after the removal.
  Copies remain in the raw source downloads and in old `data/backup_*` folders, and in
  `data/export/pii_project_upload.zip` (the November Drive upload pack); never in git.

## More look-alike wordings for train, 2026-12-15 (done)

- Train had **one** sentence per look-alike number kind and variety (42 in total), so XLM-R could learn the sentence
  instead of the context. `resources/sl/negative_wordings.csv` adds 5 per slot (210, agent-written).
- **Review (user's CSVs):** 209 marked good, 0 fixed, 0 removed, 1 without an answer (`receipt_number_account:1:si-en`,
  not used). The two files were saved about 3 minutes apart, so treat this as a light check.
- `negatives --rewrite-train`: 1,981 of the train hard negatives got a new sentence, same base text and number; the rest
  keep the original (hash choice) or are human-reviewed. 4 then failed the code-mixing check and dropped out.
  Train now has 5-6 wordings in each of the 42 slots.
- **Splits: 11,314 / 2,304 / 2,934.** Validate and test are byte-identical to before. No PII record changed. Gates met.
- `data/export/ner_training.zip` rebuilt (18:20, 17.0 MB): **use this one for Colab**.
- L1 engine 2.0 train scores in `data/results` are from the old train wordings.
- Fixed: re-running `src.validate.checks` forgot the `changed_after_review` tag.
- Backup before the change: `data/backup_pre_wordings_20261215/` (also holds the old zip, for a before/after comparison).

## XLM-R first result, 2026-12-25 (validate only; test NOT scored)

`xlmr_b` (stage A English, then stage B Sri Lankan), trained by the user on a Colab T4. Model and `training.json` are on
Drive (`PII_Project/models/xlmr_b`) and on the PC (`data/models/xlmr_b`). Scores: `data/results/ner/xlmr_b_validate.json` (taken from the
downloaded notebook's output). Exact span + type, 2,304 validate records.

- **Micro P .931 / R .969 / F1 .950**, macro F1 .959. Weakest: LOCATION F1 .863, PERSON .919 (225 false positives),
  ADDRESS .933, IP .937. By variety F1: ta-en .973, si-en .961, ta .953, si .940, si-rom .940, ta-rom .932.
- **Look-alike numbers flagged: 2 of 609 (0.3%)**, against 165 of 609 (27.1%) for L1 2.0. NIC F1 .995 (L1 .887), PHONE
  .991 (L1 .915). L1 is as good or slightly better on EMAIL (.999 vs .995) and IP (.953 vs .937).
- Latency: median 13 ms, p95 16.7 ms on the T4 GPU.
- **Do not quote the 0.3%: the model uses a shortcut** (checked 2026-12-25 with `src/ner/shortcut.py`, validate text only).
  In train and validate every record without PII is a look-alike record, and no PII record holds a look-alike. The same
  look-alike clause was flagged by XLM-R:

  | Where the clause stands | Flagged |
  |---|---|
  | its own prompt (the validate score) | 2/609 (0.3%) |
  | its own prompt, on a new line | 0/105 |
  | after several prompts without PII (long text) | 12/105 (11%) |
  | after a PII record, same line | 38/105 (36%) |
  | after a PII record, new line | **81/210 (39%)**; L1 on the same texts: 46/210 (22%) |

  Worst kinds: tracking 29/30, receipt 23/30, invoice 21/30. The other way round, a real value in a look-alike style text
  is found exactly in 186/210 (89%): PHONE 58/62, NIC 74/81, BANK_ACCOUNT 54/67. Validate cannot show this problem, and
  neither can the present test split. Results: `data/results/ner/shortcut_*.json`.
- **0771234567** is tagged '07' only, because all 93 numbers with 1234567 in Sri Lankan train are unlabelled (case and policy
  numbers). Other phones in the same sentence are found in full. L1 finds it; avoid it in demos of XLM-R alone.
- CPU latency on the PC (4 threads, not quantised): median 133 ms, p95 202 ms (60 validate prompts, median 434 characters).
- Checked: model file complete; trained on the new zip (11,314 records, commit f4d66f0, best epoch 5 of 5). Stage A: F1 .957 on
  its own English validate set.
- The best epoch was chosen on validate, so these scores are slightly optimistic.

## Mixed records against the shortcut, 2026-12-25 (retrained: see the next section)

`src/sl_gen/mixed.py` -> `data/splits/sri_lankan_mixed/`. No LLM, no new Sinhala/Tamil sentences; `splits/sri_lankan` is unchanged.
- Train 11,314 + 6,400 mixed = 17,714; validate_mixed 1,200; test_mixed 1,200 (not scored). `validate.jsonl` there (3,504) is
  for choosing the best epoch only. No source or group is shared between splits.
- Train makeup: PII 10,744; PII + look-alike 3,600; look-alike only 2,870; neither 500.
- "Before" on validate_mixed: L1 2.0 flags 172/740 look-alikes (23%, all records); `xlmr_b` 61/242 (25%, a random 400 of the
  1,200 records; micro F1 .908). The notebook scores `xlmr_b` on all 1,200.
- `data/export/ner_training.zip` rebuilt (26.2 MB). The zip that trained `xlmr_b` is `data/backup_pre_wordings_20261215/ner_training_before_mixed.zip`.
- To disclose: mixed records are assembled automatically, not reviewed, and a source text can appear in up to three of them, so
  the 1,200 are not fully independent. Validate_mixed and test_mixed use the same held-out wordings as validate and test.

## `xlmr_b2`: the shortcut is mostly gone, 2026-12-27 (validate only; test and test_mixed NOT scored)

Stage B on train + mixed, trained by the user on Colab. Scores: `data/results/ner/xlmr_b{,2}_validate{,_mixed}.json`.

| | L1 2.0 | `xlmr_b` | `xlmr_b2` |
|---|---|---|---|
| validate, micro F1 | - | .950 | **.951** |
| validate, look-alikes flagged (alone in a prompt) | 165/609 (27.1%) | 2/609 (0.3%) | 35/609 (5.7%) |
| validate_mixed, micro F1 | - | .911 | **.953** |
| validate_mixed, look-alikes flagged | 172/740 (23.2%) | 188/740 (25.4%) | **32/740 (4.3%)** |

- validate_mixed F1: NIC .926 -> .989, PHONE .883 -> .981, BANK_ACCOUNT .796 -> .914, ID_NUMBER .835 -> .946. Real values next to
  a look-alike are found more often too (recall .926 -> .997 in `pii_with_lookalike`).
- **Got worse:** receipt numbers ("payment reference ...", 10 or 12 digits) are 26/63 on validate and 23/102 on validate_mixed,
  the largest group left; BANK_ACCOUNT F1 on validate .970 -> .926 (35 false positives, was 9). Tracking 4/92 and 8/102.
  Do not add "payment reference" to train: it is a held-out wording.
- Quote about 4-6% for look-alikes, not 0.3%. The best epoch was chosen on validate + mixed validate, so slightly optimistic.
- Weakest types on validate: LOCATION .874, PERSON .922 (214 of the 382 false positives).
- Checked on the PC (`data/models/xlmr_b2`): file complete, 17,714 train records, commit ca49470, best epoch 5 of 5. The shortcut test
  (`shortcut.py`, look-alike after a PII record) fell from 81/210 (39%) to 15/210 (7%).
- `src/ner/report.py` writes EDA, preprocessing and results pages (`data/results/report/`) for the supervisor.

## Why `xlmr_b2` is wrong, and what would help, 2026-12-27 (validate only)

`src/ner/errors.py` on saved predictions (`data/results/ner/predictions/`). EDA notebook: `notebooks/05_eda.ipynb` (counts only).

| View | validate | validate_mixed |
|---|---|---|
| Values: P / R / F1 | .931 / .971 / .951 | .929 / .977 / .953 |
| Values missed completely | 44 of 5,326 (0.8%) | 14 of 2,710 (0.5%) |
| Words: accuracy / false-flag rate | 99.7% / 0.26% | 99.7% / 0.30% |
| Prompt has PII or not: accuracy / false-flag rate | 97.7% / 7.3% | 98.8% / 4.8% |
| Prompts with every value exactly right | 89.8% | 89.2% |

Do not quote word accuracy alone: 93% of the words are not PII.

- **Gold labels are incomplete.** 219 of the 382 false positives on validate are "not labelled", 164 of them PERSON, mostly in WildChat
  prompts. The agent read a random 45 of the 164: about 40 are person names (fictional, public or unknown people) that the gold
  does not label. Real precision is higher than measured; train has the same gap. (An estimate of F1 about .96 made here was wrong, see below.)
  WildChat F1 .912, Nemotron .973. **Rule decided 2026-12-27: every person name counts (DATA_FORMAT section 3).**
- Wrong edges: 100. Often name + case ending, or place joined to an address.
- Possible gains without training (tried, not applied): score limit .8 gives F1 .957 / .963 and prompt false flags 4.9% / 4.0%, but
  values missed completely rise from 44 to 67 on validate. Whole-word spans add about .001-.002. Tune both in the merger.
- Label candidates may come from the model for train, but a person must accept them. For test, do not use the model's suggestions: a
  reviewer should read the prompts, or the test would lean towards this model.
- **Name run done 2026-12-27** (`src/validate/find_names.py`, Gemini Flash-Lite, all 7,197 prompts not from Nemotron, 0 failed, $0.30):

  | Split | Known names found | Missing names suggested | Prompts |
  |---|---|---|---|
  | train | 93.6% of 1,299 | 644 | 440 |
  | validate | 94.9% of 820 | 337 | 146 |
  | test | 95.9% of 1,157 | 364 | 210 |

  The agent read 80 random suggestions (train and validate): most are names of people. Seen errors: ordinary words (karunakara, "please"),
  brands, a hotel, endings kept on the name. On validate the LLM also suggests 132 of the 162 unlabelled PERSON values that `xlmr_b2` reports.
  No label has changed.
- **First review, 2026-12-27:** the user exported both files (356 prompts), but all 701 names came back "yes", also `gpt` and "biryani". The page
  started every name as "yes"; five refusals were typed as notes instead (Captain America, Yko, chanux, Walter White, Devdat).
  **So these two files do not count as human verification of each name.** The agent then read all suggestions and put the doubtful words in
  `data/review/names/doubtful.json`: 89 questions, 141 spellings, all three splits.
- **Doubtful page answered 2026-12-27** (141 spellings: 70 yes, 71 no). About 40 "yes" answers break the rule or the plain meaning (`gpt`,
  biryani, `Vina` = question, goddess names, Ajanta caves, a turtle species, invented company words): settle them with the user first.
- **Overrides:** 56 spellings changed from yes to no in `data/review/names/overrides.json` (agent's reading, `needs_review`, the user must confirm; many
  are Tamil). User's decision: `gpt` no, `Sydney` yes (the page had wrongly asked both as one question). `flex` and Don stay yes.
- **Second reading by the agent (asked for by the user), 2026-12-27:** every remaining name was read in a sentence (one sentence per different spelling).
  More refusals, for example `Ali` = elephants, a cup, a space centre, World Earth Day. 60 or so spellings lost an attached ending. All refusals with
  reasons: `overrides.json`; result with positions: `final.json` (both in `data/review/names/`, applied: see the next section).
- `xlmr_b2` found Lakshmi as a friend's name in 7 of 7 test sentences (one per style plus English) and did not flag "the Hindu goddess Lakshmi".
- **Effect on `xlmr_b2`, same predictions, validate relabelled in memory only (nothing written):**

  | Validate labels | P | R | F1 | Clean prompts flagged | Values missed completely |
  |---|---|---|---|---|---|
  | old | .931 | .971 | .951 | 46/633 (7.3%) | 44 |
  | as the user answered (+317 names) | .951 | .936 | .944 | 34/554 (6.1%) | 224 |
  | clear ones corrected (+285 names) | .951 | .941 | .946 | 35/568 (6.2%) | 192 |

  So the earlier guess of F1 about .96 without retraining was **wrong**: the LLM also found 148 names that the model misses. Look-alike false flags
  do not change. Do not pick the label version by its score. Waiting for the user: fix labels and retrain, or keep the old labels and
  report the gap as a limitation.
- Earlier plan, done: the user answers `data/review/names/review_doubtful.html` (nothing chosen beforehand) and exports `names_doubtful_a1.csv`.
  Report it as: found by an LLM, screened by an AI agent, doubtful ones decided by a native speaker. Walter White and Devdat stay PERSON under
  the rule. Then: write the import, decide train (accept the suggestions, or review a sample first), rebuild splits and mixed data, retrain,
  and score old and new models on the new labels.
- **Leftover placeholders found:** about 20 prompts still hold tokens such as `LASTNAME1_B` or `PERSON_1` (train 17, validate 1, test 4; a few
  matches such as `IP22` may be normal text). Mostly AI4Privacy. Remove them in the same rebuild and add a check for these tokens.
- **DeepSeek live balance is $0.00** (2026-12-27) although our log expected $2.29. Cause unknown; the user should look at the usage page.
- Still missing for the thesis: test score, baselines (Presidio, spaCy, GLiNER), stage A ablation, faster CPU inference.

## Names added, near copies removed, ready for `xlmr_b3`, 2026-12-27 (user approved)

- **1,071 names added** to 623 records in `data/validated` (`source_labels: ["found_name"]`), 943 of them in the final splits (127 were in near copies dropped from train, 1 in a rejected record). No text changed, no old label lost.
- **18 prompts with a leftover placeholder** set to `auto_failed` (13 train, 1 validate, 4 test). `checks.py` now catches them.
- **Near copies:** 587 train prompts dropped (347 look-alike prompts, 131 Nemotron, 89 WildChat, 17 AI4Privacy, 3 Aya; list in
  `data/splits/sri_lankan/near_copies.json`). They did not inflate the old score: `xlmr_b2` validate F1 is .947 on all prompts, .950 without them.
  Still open: about 170 test prompts resemble one of about 140 validate prompts, and stage A (English) was not checked for near copies.
- **Splits now:** train 10,714, validate 2,303, test 2,930; mixed train 17,114, mixed validate 3,503, validate_mixed and test_mixed 1,200 each.
  All leakage gates are met. 40 of 2,339 test names (1.7%) also occur in train as real names.
- **Baseline on the new validate:** `xlmr_b2` P .952 R .943 F1 .947, macro F1 .959, PERSON P .946 R .885 F1 .914, look-alikes 35/609. Scores from before
  this date use the old labels: do not compare them with `xlmr_b3`.
- `data/export/ner_training.zip` rebuilt (26.0 MB, checked). Notebook 04 scores `xlmr_b2` again and trains `xlmr_b3`; score files end in `_names`.
- Backup of the old splits and records: `data/backup_pre_names_20261227`.
- **Next:** the user uploads the zip and trains `xlmr_b3` on Colab. A Tamil speaker should still check the Tamil name decisions.

## `xlmr_b3` trained and compared, 2026-12-27

Both models on the same corrected labels. False alarms = look-alike numbers flagged. Limit = answers below this score are dropped.

| Model, limit | P | R | F1 | macro | PERSON R | False alarms | F1 mixed | False alarms mixed | Values missed completely |
|---|---|---|---|---|---|---|---|---|---|
| `xlmr_b2`, none | .952 | .943 | .947 | .959 | .885 | 35/609 | .959 | 31/740 | 186 |
| `xlmr_b2`, 0.9 | .967 | .932 | .950 | .964 | .866 | 20/609 | .967 | 17/740 | 265 |
| `xlmr_b3`, none | .934 | .960 | .947 | .949 | .937 | 78/609 | .945 | 121/740 | 76 |
| **`xlmr_b3`, 0.9** | .962 | .955 | **.958** | .965 | .929 | 34/609 | .967 | 45/740 | 134 |

- **Recommended: `xlmr_b3` with a score limit near 0.9** (confirmed: the user started the merger with it). Without a limit it is not better than `xlmr_b2`.
  F1 gain over `xlmr_b2` at the same limit: +.003 to +.015 on validate (95% bootstrap by group); no difference on validate_mixed (-.008 to +.007).
  A limit chosen on one half and scored on the other half gives .958 against .950, so the gain is not from tuning the limit.
- **Where the gain comes from:** `xlmr_b2` was trained on the old labels, `xlmr_b3` is the same recipe on the corrected data. At limit 0.9 the added names are
  found 70% against 30% (validate, 279 names). With those names left out of the scoring there is no gain: F1 .967 both on validate, .967 against .973
  for `xlmr_b2` on validate_mixed. Report it as the effect of correcting the data, not as a better method.
- The limit of 0.9 is only used in `src/ner/report.py`. The merger has its own limits (next section).
- Weak spot of `xlmr_b3`: receipt and order numbers taken for bank accounts (BANK_ACCOUNT precision .862 at 0.9; .705 without a limit).
  Possible causes, not proven: 347 look-alike prompts left train with the near copies, and chance (the false alarm rate jumps between epochs in both
  runs; one seed each). Near copies did not explain the low rate of `xlmr_b2` (6.0% on prompts without a copy).
- Files: `data/models/xlmr_b3`, `data/results/ner/*_names.json`, predictions of both models in `data/results/ner/predictions`.
  Supervisor pages remade in `data/results/report`; the images with the old labels are in `before_names/`.

## Merger built (regex + `xlmr_b3`), 2026-12-27

All 14 types, exact spans. XLM-R alone uses limit 0.9 and cannot find cards or vehicle numbers.

| Validate | P | R | F1 | macro | Look-alikes flagged | Values missed completely | Clean prompts flagged |
|---|---|---|---|---|---|---|---|
| Regex | .917 | .338 | .494 | .409 | 165/609 | 3,928 | 147/549 |
| XLM-R | .962 | .901 | .930 | .827 | 34/609 | 468 | 41/549 |
| **Merger** | .966 | .960 | **.963** | .972 | 11/609 | 118 | 21/549 |

- validate_mixed: merger F1 .973 (XLM-R .945, regex .590), look-alikes 28/740, missed 25, clean prompts flagged 9/240.
- On the 12 XLM-R types only, before the password rule: F1 .962 against .958 (validate) and .972 against .967 (mixed); 95% bootstrap of the gain
  +.002 to +.005 and +.002 to +.008. BANK_ACCOUNT F1 .919 -> .964 on validate, .902 -> .947 on mixed.
- Weakest types: LOCATION .896, ADDRESS .936 (mostly wrong edges), PERSON .941 (76 names missed completely).
- **Seen in a hand test:** "goddess Lakshmi" is now flagged as a person (`xlmr_b2` did not), and "Lakshmi Kandy wala inne" is read as one name.
- Speed on the PC without a GPU: median 178 ms, 95% under 270 ms per prompt (60 validate prompts).
- `cues.py` has a new list "password"; its two Sinhala/Tamil words (මුරපද, கடவுச்சொ) occur in train, `needs_review` by the user.
- Results: `data/results/merge_xlmr_b3.json`. The supervisor pages do not show the merger yet.

## Test set review prepared, 2026-12-27

- `data/review/test/review_sinhala.html` (150 prompts, reviewer a1) and `review_tamil.html` (150, a2; no AI4Privacy prompts, because the page may go
  to another person). Every type is in at least 12 of the 300 prompts. Pages checked in a browser; import tried on a copy of the data.
- Lists of 8 Tamil and 5 Sinhala corrections arrived (not the exports). Labels worked out from them are in `data/review/test/rulings.json` (12 prompts). They are
  only compared with the people's answers in the report; **the person's answer always decides**. Nothing in the data has changed yet.
- **Waiting for:** both exports `labels_<page>_<code>.json`. Both correction lists were made with an AI tool, so **no human check
  has happened yet**, neither Sinhala nor Tamil. A person must read each page: the first 50 prompts at least (random order, even over the
  three styles), all 150 at best. Do not write `human_verified` and do not claim a human review before that.
- Then: `label_apply` report -> `--write` -> rebuild only the test files (test and test_mixed; train and validate must stay as `xlmr_b3` saw them)
  -> leakage gates -> freeze -> score regex, XLM-R and merger once, on the whole test set and on the checked part.

## Agreement of native speakers prepared, 2026-12-28

- `src/validate/agreement.py`; pages in `data/review/agreement/`: `sinhala_a1`, `sinhala_a3`, `tamil_a2`, `tamil_a4` (.html), the same 50 test prompts
  per language, without labels or hints, no AI4Privacy text.
- **No kappa exists yet.** Waiting for `labels_agreement_<language>_<code>.json`. There is one outside speaker per language, so for now this gives
  person against our labels; kappa between people needs a second person (the user could be `a1` for Sinhala).

## Comparison with other tools, done on validate 2026-12-28

- `src/detect/baselines.py`: Presidio (`en_core_web_lg`, Sri Lankan phone region added), spaCy `xx_ent_wiki_sm`, GLiNER `gliner_multi_pii-v1`
  (zero-shot, long prompts split). Score limits from 500 train prompts (GLiNER .7, the others 0). NIC and other IDs count as one type here.
- Environment `.venv-baselines`, GLiNER model in `data/cache/hf` (`HF_HOME`). The spaCy models must be **3.8.0**; answers of a first run with 3.7
  models are kept in `data/results/baselines/spacy_models_3.7/` and are not used.

| validate, 2,303 prompts | F1 exact | F1 overlap | F1 any type | clean prompts flagged (549) | look-alikes flagged (609) | median ms | p95 ms |
|---|---|---|---|---|---|---|---|
| spaCy | .105 | .139 | .223 | 213 | 0 | 4 | 9 |
| Presidio | .319 | .362 | .462 | 445 | 428 | 11 | 32 |
| GLiNER | .658 | .744 | .776 | 136 | 30 | 446 | 1,784 |
| our regex layer alone | .494 | .494 | .494 | 147 | 165 | | |
| our detector | **.963** | **.979** | **.980** | **21** | **11** | 131 | 531 |

- validate_mixed, F1 exact: spaCy .100, Presidio .344, GLiNER .673, ours .973.
- GLiNER takes "I" and "my" (මම, நான், mama) and job words for names; weak on ADDRESS (.36) and LOCATION (.28). The limit .7 is also the best one on
  validate, and prompts that needed no splitting reach only .760 overlap, so the setup does not explain the gap.
- **GLiNER on top of our detector makes it worse:** F1 .963 -> .955 at limit .99, .871 at .7; recall rises by .0025 to .005.
- **Speed (PC, no GPU, 60 validate prompts, plugged in):** our p95 of 531 ms is over the 200 ms target (another sample gave 270). Open: faster CPU inference.
- Say in the thesis: the tools were not made for Sinhala or Tamil, and our model was trained on data of the same kind as validate.
- Not done: the same comparison on the test split, once, after the freeze.

## Overfitting check, 2026-12-28

- Full detector on 300 random prompts each: train F1 .990 (95% range .982 to .997), validate .961 (.944 to .975). Gap about 3 points.
- XLM-R alone during training (validate and validate_mixed together, no score limit): .938, .934, .932, .943, .946. Look-alikes flagged rose from
  4% to 13% over the epochs; the score limit and the merger correct this (11 of 609 now).
- No generated test value occurs in train. Limits were tuned on validate, so its score may be slightly too good; real users' prompts are untested.

## Explained warnings, 2026-12-28

- `src/detect/warn.py`: `warn(found)` gives a level, a title and per value what / why / risk / advice; `mask` and `unmask` with tags such as `[NAME_1]`.
  Nothing from the text is in a warning unless `personal=True`.
- Validate, 2,303 prompts: worded as sure, right 4,897 of 4,997 (98.0%); worded as not certain, right 101 of 174 (58%). Clean prompts without any
  warning: 528 of 549. Masking fully hides 5,764 of 5,937 values (97.1%); most of the rest are names (114) and places (29). 0.06 ms per prompt.
- Prompts with personal data: 902 stop, 508 careful, 319 notice, 25 without a warning.
- Offsets are code points. **The backend must convert them for JavaScript**, which counts emojis as two.

## Backend, 2026-12-28

- `python -m backend.app`: see ARCHITECTURE. 16 tests in `tests/test_backend.py`. New packages: fastapi 0.169.1, uvicorn 0.58.0, starlette, opentelemetry-api (0.4 MB).
- Running service against the detector called directly, 100 validate prompts: masked text and every value the same, 100 of 100.
- Time on the PC, no GPU: detection median 158 ms, p95 342 ms; the service itself adds about 4 ms. Long texts: 2,000 characters 0.9 s, 5,000 2.0 s,
  20,000 (the limit) 7.9 s. The extension needs a "checking" sign for long texts.

## Chrome extension, 2026-12-28

- Warns before a message is sent: edit, mask the ticked values, or send as it is. See ARCHITECTURE for what it covers and what not.
- `scripts/test_extension.mjs`: 18 of 18 in a real Chrome with the real service and model. chatgpt.com is answered by test pages with a text field
  (as when not logged in, copied from the real page) and a rich-text box (as when logged in, **from memory, not checked against the real page**).
- Seen on the real page, not logged in: a repeated Enter is accepted. The extension itself was not tried there: the page shows a bot check to
  automated browsers, which must not be bypassed.
- 2026-12-28: the user tried it on the real ChatGPT and reports that it works (not said: logged in or not, which buttons).

## SHAP, 2026-12-28

- In the app: button "Which words mattered?", `POST /explain`, 1.7 s for a short message, about 3 to 6 s for a long one. See ARCHITECTURE.
- Settings checked on 6 longer validate prompts against 10 rounds: same picture, one word up to .10 off; cutting the text to 12 words on each side
  changed the score by .05 at most.
- Study: `src/detect/explain_study.py`, 150 values from validate, results and chart in `data/results/shap` (positions and numbers, no text).
  "Value alone" = every other word hidden, among the 10 nearest; the rest of the 25-word window stays visible.
  - **Right answers (90):** the value itself decides (share .94, words .05); alone it is enough (score .85 or more) in 77 of 90. The words help most
    for LOCATION (.19 against .81). PHONE, PASSWORD: the words add nothing.
  - **Look-alike numbers rightly left alone (30):** alone, 07X tracking numbers score 1.00 as PHONE (15 of 15) and 12-digit invoice numbers .64 as NIC;
    with their words all score .00. So the words around do decide **against** a number. Strongest: courier, bill, number (also in Sinhala, Tamil).
    Selected on being right, so this shows how the model does it, not how often.
  - **Mistakes (30):** mostly the look of the word itself (share .76). Not independent: one word stands for 5 of the 15 wrong names.
  - **Check of SHAP:** hiding its 3 top words costs .46 of the score on mistakes (3 others: .01) and .06 on right answers (.00); more in 85 of 115.
- Invented example for the thesis, same number 0774829163 as PHONE: "Please call me on ..." 1.00; "My courier tracking number is ..." .33;
  "mage courier eke number eka ..." .00.
- Limits: hidden words become `<mask>`, a kind of text the model never sees in use. Two words that only work together share the points equally.

## Speakers' answers, received 2026-12-30

Pages **with our labels shown** (`data/review/own_data/*_with_labels.html` for a3 and a2, `data/review/test/review_sinhala.html` for a1).
Compared with `label_apply.quality`. **Applied on 2026-12-30** (the user chose to use these answers instead of a page without labels).

| File | Finished | Our labels in them | Kept | Changed |
|---|---:|---:|---:|---|
| Sinhala a1 (143 of 150) | 143 | 351 | 351 | none |
| Sinhala a3 (50 of 50) | 50 | 145 | 144 | an insurance policy number: BANK_ACCOUNT -> ID_NUMBER, as in `rulings.json` |
| Tamil a2 (50 of 50, second file) | 50 | 147 | 147 | none |

- **No Cohen's kappa from these files:** the labels were shown, and Tamil has only one person. This is a check of labels, not independent marking.
- Showing the labels hides errors: a1 and a3 both kept an invoice number as BANK_ACCOUNT, and a1 a shipment number as VEHICLE_NUMBER, against the
  project's own rules. a1 left out the text with the policy number.
- Tamil came in two files: 41 finished and 1 "not sure" first, then all 50 from a page that kept these answers (`build_tamil_full.py`). The user
  received the second file and the signed form of 30 December from the reviewer by WhatsApp. **That form matches its file; use only that one.** The form of
  28 December holds the Sinhala numbers, and a version of it with edited numbers must not be used. The Sinhala form matches its file.
- Applied: 195 prompts set to human_verified (186, then 9 more from the second Tamil file), 1 label changed, also in the one mixed prompt made from it. Test 2,930 and test_mixed 1,200 as before;
  train and validate byte for byte the same; leakage gates all met. Backups: `data/backup_pre_speakers_20261230`, `data/backup_pre_tamil50_20261230`.
- Not confirmed by the user: who wrote a1, and that it was done without an AI tool. It changed no label.
- In the thesis: "native speakers checked the labels, shown to them, of 195 test prompts". Not "independent annotation", and no kappa.

## Final test score, 2026-12-30 (made once; do not tune anything on it)

Test files frozen first (`data/splits/test_freeze.json`, check with `refresh_test --check`); scoring refuses unfrozen or changed test files.
Local model gave the saved Colab answers on 100 of 100 validate prompts. `src/detect/final_test.py` -> `data/results/test/final.json` (never overwritten).

| Merged detector | Prompts | P | R | F1 | 95% interval | Validate F1 |
|---|---:|---:|---:|---:|---|---:|
| test | 2,930 | .967 | .959 | **.963** | .958 to .968 | .963 |
| test, human-checked part | 216 | .968 | .965 | .967 | .945 to .985 | - |
| test_mixed | 1,200 | .969 | .973 | **.971** | .962 to .978 | .973 |

- Alone on test: regex .498 (it finds only 6 types), XLM-R .930 (it has no card and plate types). Macro F1 merged .972.
- Clean prompts flagged: 28 of 865 (3.2%; validate 21 of 549). Look-alikes flagged: 15 of 971 (test), 22 of 740 (test_mixed).
- Values missed completely: 156 of 6,680 (2.3%), of these 107 PERSON and 26 LOCATION.
- Weakest types: LOCATION .895, BANK_ACCOUNT .935 (validate .964), ADDRESS .941, PERSON .942. All others .978 or more.
- Ready-made tools on the same test prompts (`data/results/test/baselines.json`, limits chosen on train; F1 exact / overlap / clean prompts flagged of 865):
  spaCy .104 / .141 / 334, Presidio .312 / .352 / 715, GLiNER .664 / .750 / 197, ours .963 / .976 / 28. On test_mixed .096, .341, .675, ours .971.
- Say in the thesis: the full detector was scored on test once, but the regex layer alone had been scored on it before (engine 1.0 and 2.0, section "L1 regex engine").
- Page for the supervisor: `python -m src.ner.report 4_final_test` -> `data/results/report/4_final_test.html` (.png beside it).
- Limit: test comes from the same generation pipeline as train, so this says nothing about real users' prompts.

## Immediate next steps (in order)

Next (2026-12-28, after SHAP): open, ask the user (Sinhala/Tamil warning texts, implicit PII, user study). In parallel: the native
speakers check the test pages, then freeze `test` and `test_mixed` and score them once. After that: user study.
The lines below are older.

Next (2026-12-15): XLM-R code is ready (`src/ner`, notebook 04), **not trained yet**: run the notebook on a Colab GPU.
Also: native review of `src/detect/cues.py`; review and freeze the test split.
The list below is from November and is finished.


1. **Confirm Nemotron stage 2** (above). If incomplete, resume it with `NEMOTRON_CHUNK = 0`.
2. In Colab: save the cache to Drive (`colab.save_cache()`), re-run the first cell to pull the latest code.
   The user asked to **stop there** for now: do not start WildChat/Aya until the user says so.
3. When resumed later: WildChat `--new 3000` and Aya `--new 200` (chunked, default `--chunk 300`), then
   checks → review sheet → the user reviews → `review_import` → splits. Report cost after each.
4. Local copy: data generated on Colab lives on Drive; if work moves back to the PC, download it into `./data`.

## Run 2, 2026-11-27: close issues 17-20 (done, **all gates met**)

- **Result (15:35-18:52):** DeepSeek $4.84 -> $2.29 (= $2.55). Written: WildChat +63 (ID prompts) +1,434;
  Nemotron TIN/IP 513, passwords 892, bank 1,498, usernames 598; AI4Privacy 937; Tamil negatives +~700.
- **Splits then 11,324 / 2,304 / 2,935** (train / validate / test; validate file still `dev.jsonl`).
  Test: real prompts 46% of PII records (WildChat 894, Aya 12, Nemotron 963, AI4Privacy 94); 0 test values
  seen in train for every type; lowest type IP_ADDRESS 168; non-NIC ID 239; 0 negatives on a train
  template; lowest negative variety ta-en 125. Checks: 16,562 / 17,189 passed.
- **Back to review:** 12 records tagged `changed_after_review` (8 test, 4 validate), list in
  `data/review/changed_after_review_20261127.csv`.


- **Was scheduled as:** Windows task "PII dataset off-peak run 2", 2026-11-27 15:35 (Sri Lanka), runs
  `scripts/offpeak_run_2.ps1` (log: `data/logs/offpeak_run2_<stamp>.log`, backup `data/backup_pre_offpeak2_<stamp>/`).
  Expected cost about $2.50 on DeepSeek off-peak (balance $4.84; re-read before every paid step). AI4Privacy
  included (user approved 2026-11-27).
- **Free, already done:** WildChat 5 shards imported (7,646 prompts, was 1,491); full Nemotron-PII imported
  (87,498, was 49,108); AI4Privacy English rows with passport/licence numbers imported (11,178,
  `sources/ai4privacy`). Old sources backed up in `data/backup_sources_20261127/`.
- **Code:** per-kind split shares (`split.shares_for`), `refill --avoid-train-values --resample-reviewed`,
  `leakage --gate` (targets in DECISIONS 2026-11-27), checks drop verdicts when text changed
  (`changed_after_review`), `pipeline --match` and `--labels LABEL:SUBTYPE`, `negatives --rewrite-heldout
  --include-reviewed`, `src/sources/ai4privacy.py`.
- **Dry run (fake model, scratch copy):** every step OK, all gates met, 0 validate/test records sharing a
  train value; 5 reviewed PII records and 6 reviewed negatives change and go back to review. Real yields are
  lower (WildChat keeps ~25% of prompts), so check the gates in the real log.
- **AI4Privacy is opt-in** (`-IncludeAI4Privacy`; licence forbids sharing derivatives). Without it, the
  non-NIC ID_NUMBER gate (>= 100 test spans) is expected to fail (~55).

## Gap fixes 2026-11-26 (off-peak DeepSeek run + free fixes)

- **Off-peak run** (`scripts/offpeak_run.ps1`, Windows task, 15:35–16:19): DeepSeek balance $3.63 → $2.84 (≈ $0.80).
  Nemotron ID/IP records 1,763 written (37 rejected); WildChat +208; Tamil code-mixed negatives
  (`negatives_ta_mix/`, LLM code-mixed Aya bases, tag `llm_codemixed_base`) 543.
- **Name pools:** ~20% of names/places reserved for validate/test (`personas.name_pool`, `pool_for` by split);
  all unreviewed records re-filled (`refill --name-pools`). Test values seen in train: PERSON 22% → 3.0%,
  LOCATION 12% → 0.5%, NIC 0%. Remainder = 18 human-reviewed test records (never re-filled); ADDRESS 7.9%
  (only 10 street stems).
- **TIN:** `ID_NUMBER/OTHER` (Nemotron tax_id) is filled as a 9-digit Sri Lankan TIN. Test: NIC 53 → 159,
  IP 18 → 83, non-NIC ID 0 → 25 (all TIN; no passport/driving licence yet).
- **Template hold-out:** `negatives.HELDOUT` wordings for every kind × 6 varieties; validate/test negatives use
  them (`make`, and `--rewrite-heldout` rewrote 652 existing records in place, no LLM; 4 reviewed kept).
  Test negatives using a training template: 100% → 3 records. Backup: `data/backup_pre_heldout_20261126-163742/`.
  **HELDOUT and CLAUSES_TA_MIX wordings need native review.**
- Splits now 8,122 / 1,014 / 1,036 (validate file is still named `dev.jsonl`; user prefers "validate").
- **Still open:** source balance (88% Nemotron; ~3,000 more WildChat prompts on Drive), passports/licences
  (AI4Privacy importer), native review of the test split, then freeze.

## Dataset assessment (2026-11-20, after the user finished the Sri Lankan part)

`data/splits/sri_lankan`: **4,362 / 550 / 550** (5,462). All files pass `python -m src.pii_data`; 0 duplicate
texts; 0 groups crossing splits; all 78 tests pass.
- 3,299 PII records (Nemotron 2,670, WildChat 598, Aya 31) + 2,163 hard negatives (40% of the set; plan was
  15–20%, down-sample at training time). External test: `splits/multiner` 11,508.
- Varieties: si 674, ta 665, si-rom 513, si-en 488, ta-en 480, ta-rom 479.
- PII records containing each label: PERSON 66%, EMAIL 45%, ADDRESS 36%, PHONE 34%, LOCATION 29%, DOB 15%,
  ID_NUMBER 12%, USERNAME 9%, PASSWORD 6%, IP 3%. NIC spans: 227 NIC_NEW + 205 NIC_OLD (thin for the headline PII).
- Translators: 2,300 records `deepseek:deepseek-flash`, 999 `vertex:gemini-3.5-flash`.
- 143 PII records still contain obvious US context words (USA, California, SSN, `$`): fix or drop before training.
- Human review: 137 records (2.5%), single reviewer, all accepted; the 2,901 merged records are unreviewed.

**Next (whole FYP):** AI4Privacy → v1 migration (no LLM), regex layer (NIC/+94/email), XLM-R training
(AI4Privacy stage 2 → Sri Lankan stage 3) with learning curve, GLiNER/Presidio baselines, implicit-PII
classifier, SHAP, FastAPI + Chrome extension, evaluation. None started.

## Known gaps and backlog

- **Audit of merged set (2026-11-20, no LLM):**
  - **Two translators mixed:** all 2,901 merged records (archive run) used `deepseek:deepseek-flash` for
    translator/codemixer/inserter; the 2,603 local ones used `vertex:gemini-3.5-flash` (the DECISIONS choice).
    FLORES chrF++ DeepSeek 49.2 si / 50.7 ta vs Gemini 50.7 / 52.6. Record `generation.models` says which.
  - **FIXED (filler 1.1) — gender mismatch:** persona sex was random. Now `src/translate/gender.py` reads
    titles next to a name and (single-person records) he/she/self words from the translation and the English
    source; cue words in `resources/sl/gender_cues.csv` (**Sinhala/Tamil cues need native review**).
    Mismatches in records with a clear pronoun: 19/36 → 0/36 (3 left flagged were audit false positives).
  - **FIXED (filler 1.1) — repeated address:** Nemotron `postcode` fields (labelled ADDRESS) were filled with a
    whole address. Now `mask` marks them `part=postcode` and fill writes only a postcode; different
    placeholders of ADDRESS/LOCATION/PHONE/EMAIL/USERNAME/IP never get the same text. Repeated-address
    records: 261 → 22. Most postcodes are synthetic (`address:postcode_only_synthetic`, 317) because
    `places.csv` has few postcodes, so they need not match the city.
  - **Re-fill done 2026-11-20** with `python -m src.translate.refill data/generated/sri_lankan` (no LLM):
    537 records re-filled, 2,684 unchanged, 118 human-reviewed left untouched. Records whose source is not
    in local `data/sources` (2/3) get postcode slots by a position rule (95% precision, 86% recall on the
    1/3 with sources). Checks, validator and splits re-run: 5,462 pass, splits 4,362/550/550.
  - **Foreign context left:** US words (Maricopa, California, Mexican, SSN…) remain in 111/2,336 new vs
    9/1,003 old positive records: DeepSeek localises less.
  - Minor: 7 unlabeled source emails (john.doe@…), private IPs inside URLs unlabeled (by design).

- **LLM judge step not implemented.** Role `judge` (`vertex:gemini-3.5-flash-lite`, Flex) is configured;
  `src/validate/judge.py` and `prompts/judge_v1.md` do not exist yet. Estimated cost ≈ $0.40 per 1,000 records.
- **Back-translation chrF check** (planned in the validation design) not implemented.
- **Unreviewed resources:** `resources/sl/address_words.csv`, `streets.csv`, `months.csv` (agent-written
  Sinhala/Tamil), 3,590 LLM-filled name/place spellings (`source` contains `+llm`), and the hard-negative
  clauses in `src/sl_gen/negatives.py` (`CLAUSES`). All need native-speaker review.
- **Source balance:** most records come from Nemotron (documents/forms); real chat-prompt style (WildChat) is
  under-represented. More WildChat shards would help.
- No hard negatives for `ta-en` / `ta-rom` (no real base corpus); no real Tamil code-mixing reference pool.
- Single reviewer; a second annotator on ~50 records would give Cohen's kappa (`review_import` computes it).
- Phase 2 (AI4Privacy) and all model training not started. README "Project Structure" is aspirational.
