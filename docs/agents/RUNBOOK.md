# Runbook

Exact commands. On the PC use Git Bash with `export PYTHONIOENCODING=utf-8` and the venv interpreter
`.venv/Scripts/python.exe` (shown as `py` below).

## 1. Local setup (PC)

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
cp .env.example .env        # then fill keys; never commit .env
```

`.env` keys: `GOOGLE_CLOUD_PROJECT` (Vertex project id), `GOOGLE_CLOUD_LOCATION=global`, optional
`VERTEX_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN` (gated datasets).

Vertex auth on the PC uses Application Default Credentials. gcloud is installed at
`C:\Users\Dell\AppData\Local\Google\google-cloud-sdk\bin\gcloud.cmd` (not on PATH in older shells):

```bash
gcloud auth application-default login
```

## 2. Checks that cost nothing

```bash
for t in tests/test_*.py; do py "$t" | tail -1; done          # all tests
py -m src.llm.smoke --dry-run                                  # mock provider
py -m src.translate.pipeline --source nemotron --new 20 --dry-run
py -m src.llm.cost                                             # spend + remaining credit
py -m src.pii_data <file.jsonl> [...]                          # validate records
```

### L1 regex engine

```bash
py -m src.detect.regex_engine "my NIC is 921234567V"                                  # try one text
py -m src.detect.evaluate data/splits/sri_lankan/train.jsonl --errors 10              # tune on train only
py -m src.detect.evaluate data/splits/sri_lankan/test.jsonl --out data/results/<name>.json   # final score, no --errors
```

### Look-alike wordings for train (free)

```bash
py -m src.sl_gen.wordings --review                      # check the list, write data/review/wordings_review.html
py -m src.sl_gen.wordings --apply <csv> [<csv>]         # record the reviewer's answers
py -m src.sl_gen.negatives --rewrite-train --dry-run    # then without --dry-run; next: checks, split, leakage --gate, ner.pack
```

### XLM-R (training needs a GPU: use Colab)

```bash
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # PC without a GPU
py -m pip install -r requirements-train.txt
py -m src.ner.data data/splits/sri_lankan/train.jsonl --examples 20        # spans lost by tokenising
py -m src.ner.english                                                      # stage A data
py -m src.sl_gen.mixed      # after every new split: -> data/splits/sri_lankan_mixed/ (free, 10 s)
py -m src.sl_gen.english_lk names --part 1/3                               # names without a label, 20 min; 2/3 and 3/3 beside it
py -m src.sl_gen.english_lk build                                          # English prompts with Sri Lankan details; then: mix
py -m src.ner.pack                                                         # -> data/export/ner_training.zip
py -m src.ner.train --out data/models/smoke --limit 160 --epochs 2 --batch-size 8 --max-len 256   # code check on CPU
py -m src.validate.find_names --dry-run                        # missing PERSON labels: size and highest cost, no model
py -m src.validate.find_names --splits validate --limit 60     # PAID trial (about $0.01); read known_names_found first
py -m src.validate.names_review validate test                  # pages to accept or reject the suggested names
py -m src.validate.names_apply --dry-run                       # add the reviewed names to data/validated (then without --dry-run)
py -m src.pii_data.split data/validated/sri_lankan --out data/splits/sri_lankan   # 1. always followed by 2 and 3
py -m src.pii_data.near_copies data/splits/sri_lankan --drop   # 2. near copies of validate/test leave train
py -m src.sl_gen.mixed                                         # 3. rebuild the mixed prompts, then src.pii_data.leakage --gate
py -m src.ner.errors data/splits/sri_lankan/dev.jsonl data/results/ner/predictions/xlmr_b2_validate.jsonl   # why it is wrong
py -m src.ner.report        # EDA, preprocessing and results pages -> data/results/report/ (needs xlmr_b2 and xlmr_b3 predictions)
.venv-baselines/Scripts/python.exe -m src.detect.baselines run gliner train validate validate_mixed   # own environment: requirements-baselines.txt
py -m src.validate.refresh_test --check          # are the frozen test files unchanged?
py -m src.detect.password_check                  # simple passwords with and without the rule, on made-up prompts (resources/checks/passwords.json)
py -m src.detect.final_test report               # shows the final test score (made once, data/results/test/final.json)
py -m src.detect.final_test english              # the one English test score (shows the saved result)
py -m src.detect.compare_models xlmr_b3 xlmr_b4  # keep the new model? validate prompts only, fixed rule, from saved answers
py -m src.detect.ablation report                 # the ablation table from saved answers, 15 s; then: py -m src.ner.report 5_ablation
py -m src.detect.baselines compare validate validate_mixed --out data/results/baselines/report.json
py -m src.validate.label_review                                      # test-set check pages -> data/review/test/
py -m src.detect.warn data/models/xlmr_b3 "mage nama Kamal, NIC eka 902483459V"   # the warning and the masked text
py -m backend.app                    # the detection service on http://127.0.0.1:8765 (Ctrl+C stops it); --regex-only runs without the model
py -m src.detect.explain data/models/xlmr_b3 "mage nama Kamal, call 0774829163"      # SHAP: which words moved the model
py -m src.detect.explain_study run --part 1/2      # SHAP study on validate, 2/2 beside it; then: py -m src.detect.explain_study report
node scripts/test_extension.mjs      # the extension in a real Chrome with a temporary profile, about 90 s; port 8765 must be free
node scripts/test_extension.mjs --running --only marks      # with the service that runs already (skips the test without a service); only some tests (a regular expression)
# install: chrome://extensions -> Developer mode -> Load unpacked -> the folder chrome-extension; start the service; open chatgpt.com
py -m src.validate.warning_texts page ta data/review/warning_texts/tamil_texts_check.html     # check page for a native speaker (or: page si ...)
py -m src.validate.warning_texts apply data/review/warning_texts/answers_ta.json              # writes the corrections; all or none
py -m src.validate.agreement build                                    # pages without labels for native speakers -> data/review/agreement/
py -m src.validate.agreement report labels_agreement_*.json           # kappa and F1 between people, and against our labels
py -m src.validate.label_apply labels_sinhala_a1.json labels_tamil_a2.json   # report; --write corrects data/validated
py -m src.validate.refresh_test --write      # then: these labels into test and test_mixed only; --freeze before scoring, --check after
py -m src.detect.merge data/models/xlmr_b3 "mage nama Kamal, call 0774829163"      # regex + XLM-R on one text
py -m src.detect.evaluate_merge validate validate_mixed --out data/results/merge_xlmr_b3.json   # saved predictions, seconds
py -m src.ner.shortcut <model dir> data/splits/sri_lankan/dev.jsonl --test lookalike_in_pii   # also: pii_in_lookalike, controls
py -m src.ner.predict <model dir> --text "..."
```

Colab: upload the zip to `MyDrive/PII_Project/`, open `notebooks/04_xlmr_training.ipynb` from branch `Data` (push
first), choose a GPU runtime, run the cells in order. Re-run `english` and `pack` whenever the splits change. Models are
trained on local disk and only the best epoch is copied to Drive: replacing 3 GB checkpoints on mounted Drive fills
its trash and the 15 GB quota.

## 3. Paid steps (ask the user first; check cost before and after)

```bash
py -m src.llm.smoke --model vertex:gemini-3.5-flash
py -m src.sources.run nemotron|wildchat [--shards N]|aya|multiner|codemix|flores
py -m src.translate.pipeline --source nemotron --new 2500 --batch-size 6 --workers 8     # chunked by default (300)
py -m src.translate.pipeline --source wildchat --new 3000 --batch-size 6 --workers 8
py -m src.translate.pipeline --source aya --new 200 --batch-size 6 --workers 8
py -m src.sl_gen.negatives --n 400                                                       # free
py -m src.sl_gen.run fill-scripts                                                        # LLM spelling fill
py -m src.translate.benchmark --models vertex:gemini-3.5-flash --langs si,ta --limit 200
```

`--new N` = next N source records not yet written and not rejected before for a content reason.
`--limit N` = first N in stable order (older stages). Re-running a command resumes; cached answers are free
**only if** batch size, chunk size, prompts and models are unchanged.

### Label set v2 records (bank accounts, cards, vehicle numbers) with DeepSeek

```bash
py -m src.llm.cost                                   # providers.deepseek.remaining_usd must cover the run
py -m src.translate.pipeline --source nemotron --new 2000 --chunk 300    --labels BANK_ACCOUNT,CREDIT_CARD,VEHICLE_NUMBER    --models translator=deepseek:deepseek-flash,codemixer=deepseek:deepseek-flash,inserter=deepseek:deepseek-flash
py -m src.sl_gen.negatives --v2 --n 150              # free: v2 look-alike hard negatives
py -m src.validate.review_export data/validated/sri_lankan --labels BANK_ACCOUNT,CREDIT_CARD,VEHICLE_NUMBER
```

Add `--dry-run` to test without paying. The DeepSeek balance is read from `[budget.providers.deepseek]` in
`configs/llm.toml` (`credits_usd`, and `since` = time of the last top-up, so older calls are not counted).

## 4. After generation (free)

```bash
py -m src.translate.refill data/generated/sri_lankan --dry-run  # re-fill values after fill.py fixes (no LLM; skips human-reviewed)
py -m src.validate.checks data/generated/sri_lankan              # -> data/validated (keeps review verdicts)
py -m src.validate.review_export data/validated/sri_lankan --per-group 5 --negatives --out data/review/stageN.html
#   user opens the HTML in a browser, marks records, clicks Export CSV
py -m src.validate.review_import data/validated/sri_lankan data/review/review_*.csv
py -m src.pii_data.split data/validated/sri_lankan --out data/splits/sri_lankan
py -m src.pii_data.split data/sources/multiner --out data/splits/multiner --all-test --keep human_verified
```

## 5. Colab (full runs; outputs on Google Drive)

Notebook: `https://colab.research.google.com/github/sakuna47/real-time-multilingual-pii-detection/blob/Data/notebooks/03_sl_dataset.ipynb`
(loads from GitHub branch `Data`, so push code first). CPU runtime is enough.

1. Cell 1 mounts Drive, clones/pulls `Data`, installs requirements. Re-run it to pull new code.
2. Cell 2 sets `PII_DATA_ROOT=/content/drive/MyDrive/PII_Project` and the project id, loads Colab Secrets
   (each secret needs *Notebook access* turned on **for this notebook**), signs in to Google Cloud for Vertex
   (pop-up; the user approves), unpacks a one-time upload zip, restores the cache, starts the 5-minute cache sync.
3. Smoke + cost cell, import cell (skips what exists), stage cells, checks/review/splits cells, finish cell
   (`colab.save_cache()`).

Moving local work to Drive: `py -m src.common.pack` → `data/export/pii_project_upload.zip`; the user uploads it
to `MyDrive/PII_Project/`; cell 2 unpacks it once.

Colab gotchas seen so far:
- The Colab Google account is not the project owner; it was granted **Vertex AI User** on the project. A 403
  `aiplatform.endpoints.predict` means the signed-in account lacks that role (IAM changes take ~1-2 minutes).
- Secrets show `False` until *Notebook access* is enabled for this notebook (GitHub-loaded notebooks count as new).
- The page can lose its connection during long cells ("Resuming execution"). The runtime may keep running;
  check *Runtime → Manage sessions* before starting anything again, so work is not duplicated.
- The Colab terminal panel did not accept typed input through browser automation; use notebook cells instead.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `403 PERMISSION_DENIED aiplatform.endpoints.predict` | signed-in account lacks Vertex AI User on the project |
| `403 API_KEY_SERVICE_BLOCKED` (Gemini) | key restricted; use Vertex or a fresh AI Studio key |
| `429 … FreeTier … limit: 20` | Gemini AI Studio free tier: 20 requests/day/model; use Vertex |
| `400 Developer instruction is not enabled for api version v1` | Gemini adapter must use `v1beta` (already set) |
| `402 Insufficient Balance` | DeepSeek account has no credit |
| Vertex `404 … gemini-2.5-flash` | model not offered to the project on Vertex; use 3.5-flash / flash-lite |
| `UnicodeEncodeError` in console | set `PYTHONIOENCODING=utf-8` |
| `resources/sl has no complete rows…` | run `py -m src.sl_gen.run fill-scripts` (paid) or point `PII_RESOURCES_DIR` at fixtures |
| Wikidata `429` | WDQS limited to ~1 request/minute; queries in `src/sl_gen/resources.py` sleep between calls |
