# Issue list

Open problems, limits and unanswered questions, in one place. Update it when one is found, changes or is closed; details stay in
[STATUS.md](STATUS.md). Numbers are never used again. (The "issues 17-20" in older notes belong to another list, closed on 2026-11-27.)

**State:** open = nothing done yet, working = in progress, waiting = needs the user or a native speaker, limit = known and accepted (goes into
the thesis), closed.

## Detection

| # | Found | Issue | Evidence | State | Next step |
|---|---|---|---|---|---|
| 1 | 2026-12-31 | English with **foreign** details got worse after the Sri Lankan training | F1 .961 -> .801, whole detector .784; mostly foreign ID numbers | limit | outside the scope: say it in the thesis. `xlmr_b4` is prepared in case it is wanted |
| 3 | 2026-12-31 | Foreign phone numbers without + or 00 are dropped | 228 of 485 phones that XLM-R had right | limit | accept them at a score of .99 or more (tried on validate: English .784 -> .803, no change on Sri Lankan prompts); not needed for Sri Lankan users |
| 4 | 2026-12-30 | A password without a number ("the password is colombo"), or before the password word, is missed | 0 of 6 and 0 of 6 made-up prompts | limit | say it in the thesis |
| 5 | 2026-12-30 | "my reference number is <12 digits>" is flagged as a bank account | score .99 | limit | the user can keep it with one click |
| 6 | 2026-12-28 | Weakest types: LOCATION, BANK_ACCOUNT, ADDRESS, PERSON | test F1 .895, .935, .941, .942 | limit | report per type |
| 7 | 2026-12-28 | Slow without a GPU: target p95 under 200 ms is not met | p95 270 to 530 ms, typical 131 ms | limit | set aside by the user; 8-bit ONNX is the first thing to try |
| 8 | 2026-12-27 | Implicit PII (poster, configuration 8) is not built | - | waiting | user: build it, or name it as future work |
| 26 | 2026-12-31 | English prompts with a harmless number (receipt, reference, courier) are flagged too often, mostly as a bank account | 44 of 300 on the English test set; BANK_ACCOUNT F1 .704 there | open | a rule for such words, chosen on validate, or `xlmr_b4` |
| 27 | 2026-12-31 | Driving licence numbers are missed in short English sentences | 6 of 7 ("Licence no B2533509 was issued to") | limit | report ID_NUMBER .870 in English |

## Data and evaluation

| # | Found | Issue | Evidence | State | Next step |
|---|---|---|---|---|---|
| 9 | 2026-12-30 | Test prompts come from the same process as the training prompts, so real use may be worse | - | limit | say it in the thesis; the user study can give real prompts |
| 10 | 2026-12-30 | Few test prompts are checked by a person | 216 of 2,930, with our labels shown; the poster says 500 to 1,000 | waiting | user: check more, or change the claim |
| 11 | 2026-12-30 | The PASSWORD score only holds for passwords with a symbol | all 200 test passwords have one | limit | say it in the thesis |
| 12 | 2026-12-30 | The test score belongs to merger 1.0, the app runs 1.1 | F1 .963 | limit | report both versions; `xlmr_b4` would need its own test score beside it |
| 13 | 2026-12-31 | Real chat prompts hold names that nobody labelled | found while building `english_lk` | closed for the new set | such prompts are left out of the new set: 191 train, 92 validate, 210 test |
| 14 | 2026-12-31 | Configuration 5 against 4 differs in more than the language (more epochs, mixed prompts) | - | limit | say it beside the ablation table |
| 15 | 2026-12-27 | About 170 test prompts resemble a validate prompt | near-copy check | limit | none were in train |
| 28 | 2026-12-31 | Mild overfitting | F1 .992 on train prompts, .963 on validate and on test | limit | report the gap |
| 25 | 2026-12-31 | A few AI4Privacy documents were cut into parts (A, B ...) that lie in different splits | 6 of 2,930 test and 6 of 2,303 validate prompts share a document (other part, other text) with a train prompt; 39 of 1,912 English validate prompts are the source of a translated train prompt | limit | the same for `xlmr_b3` and `xlmr_b4`; use `english.family` as the group in a new split |

## Texts, people and study

| # | Found | Issue | State | Next step |
|---|---|---|---|---|
| 16 | 2026-12-30 | 127 Sinhala and 127 Tamil texts of the extension are not checked by a native speaker | waiting | pages in `data/review/warning_texts/`; then `python -m src.validate.warning_texts apply` |
| 17 | 2026-12-30 | Sinhala and Tamil password examples and cue words are not checked | waiting | user |
| 18 | 2026-12-31 | User study not prepared; state of the ethics form unknown | waiting | user: was the form sent in? |
| 19 | 2026-12-31 | The options at the marks cannot be reached with the keyboard alone | open | small change in `chrome-extension/live.js` |
| 20 | 2026-12-31 | The extension works on chatgpt.com only | limit | say it in the thesis |

## Closed

| # | Closed | Issue | How |
|---|---|---|---|
| 2 | 2026-12-31 | English prompts with Sri Lankan details were never tested | new set `splits/english_lk`; one test score: F1 .960 |
| 21 | 2026-12-31 | A stopped name search lost all its work | every answer is saved at once; a new start continues |
| 22 | 2026-12-31 | The choice of English prompts changed from run to run | equal matches are now ordered by id; two runs agree exactly |
| 23 | 2026-12-31 | The ablation table of the methodology was missing | configurations 1 to 7 done |
| 24 | 2026-12-30 | Simple passwords ("123456") were missed | rule in the regex layer (engine 2.1, merger 1.1) |
