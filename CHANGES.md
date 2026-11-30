# What was fixed, and how

## Apply it (about 10 minutes)

1. Copy every file from this folder over your repo (same names). New files: `guardrails.py`, `semantic_cache.py`,
   `ingest_sections.py`, `calibrate.py`, `tests/`. Replaced: `rag_pipeline.py`, `api.py`, `Dockerfile`, `requirements.txt`,
   `.env.example`, `.github/workflows/ci-cd.yml`, `README.md`.
2. `pip install -r requirements.txt` (plus `pip install torch` if you don't have it).
3. **`python ingest_sections.py`** rebuilds `chunks.json`, `bm25_index.pkl`, `qdrant_data/` and `index_meta.json`.
   This step is mandatory. The app refuses to start without a matching `index_meta.json`.
4. `python -m pytest -q` (44 tests, no models needed).
5. `python calibrate.py` prints the rerank scores and cache similarities you need to tune three thresholds (see below).
6. `uvicorn api:app --port 8000`, then commit `chunks.json`, `bm25_index.pkl`, `qdrant_data/`, `index_meta.json`.

## Problems found and fixes

| # | Problem | Why it mattered | Fix |
|---|---------|-----------------|-----|
| 1 | The corpus was split **by PDF page** (16 chunks). Pages mixed sections with different access levels, and doc ids drifted (the break-glass appendix was labelled ENG-001). | Page 14 held FIN-001 "Outlook" (manager/admin) but was tagged for employees: a real leak. Eight pages hid open content from employees, so 9 of 28 spot-checked golden questions could not be answered by their role. Citations named the wrong documents. | `ingest_sections.py` holds the access policy as a manifest and builds one chunk group per section. Every chunk inherits its section's roles. The build fails on any violation (restricted chunk visible to employees, secret in an employee-visible chunk, missing section). 41 chunks, correct roles. |
| 2 | **The vector index and the app used different embedding models.** The notebook indexed with `bge-small`; the app embedded queries with `all-MiniLM`. Both are 384-dim, so nothing errored. | Dense search compared vectors from two unrelated spaces. It looked fine only because the corpus was tiny and the reranker rescored everything. | One model setting (`BAAI/bge-small-en-v1.5`, your original choice) used for both. Ingestion writes `index_meta.json`; the app **refuses to start** if the model or tokenizer differs. BGE query prefix added. |
| 3 | BM25 was indexed on sub-word pieces but queried with whole words. | Rare terms ("lakh", IDs) matched poorly. | One shared `tokenize_lexical()` used by ingestion and queries. |
| 4 | Role filter ran **after** retrieval on the top 16 only. | In a larger corpus, restricted chunks could crowd out every allowed result. | Qdrant payload filter on `allowed_roles`, BM25 masking before the top-k cut, and a per-record re-check as defence in depth. |
| 5 | `access_denied` was true for almost any query, so the UI faked its counter (it looked for the word "finance"). | The access-denial metric meant nothing. | A governance gate decides the outcome (below). `access_denied` is true only when the question really targets restricted content. |
| 6 | **No input guardrail.** | The "Input guardrail: Passed" badge was decorative. | `guardrails.check_input`: prompt injection, system-prompt extraction, credential requests (including translate/spell/acrostic tricks), identity or authority spoofing, and out-of-policy requests. It runs before any retrieval. Normal policy questions ("minimum password length") pass. |
| 7 | **No output guardrail.** | A leaked secret would reach the user, even an admin. | `OutputGuard`: a registry of secret values extracted from flagged chunks, plus generic detectors (password assignments, 12+ digit account numbers, password-like tokens). It redacts for every role and blocks the response if a restricted value appears for a non-admin. |
| 8 | The "semantic" cache was an exact-match hash. | Paraphrases never hit. | `SemanticCache`: a hit needs the same role, the same corpus fingerprint, cosine similarity above threshold, **and** agreement on salient terms (numbers, IDs, rare corpus words). The guard is why "casual leave" never matches a cached "sick leave" and "L3" never matches "L4". Only clean, cited answers are cached. |
| 9 | No "I don't know" gate (`min_ce_score` was -10). | Off-topic questions still reached the LLM. | The gate compares the best rerank score among readable chunks with the best among hidden chunks (hidden text is scored in memory and never returned). |
| 10 | Refusals named blocked documents, and the API returned their ids. | It confirmed which restricted documents exist. | Generic messages ("This isn't available for the employee role."). The API returns a count only (`denied_count`). |
| 11 | The trace panel animated "Passed" on a timer. | It showed success while the request was failing. | The backend returns a real `trace` of 10 stage events. The UI renders those. Counters come from `guardrail`, `access_denied` and `cache_hit`. |
| 12 | A crashed or killed request reached the browser as an empty body (`Unexpected end of JSON input`). | Hard to diagnose. | Errors always return JSON; the UI explains an empty body; models load at startup (`WARMUP_ON_STARTUP`), so a memory problem shows in the boot log; per-IP rate limit on `/ask`. |
| 13 | Chunk text was lowercased (`tokenizer.decode`), and CI only checked that `chunks.json` was non-empty. `requirements.txt` listed unused libraries. | Lowercase answers; CI verified nothing; larger image. | Chunks keep the original text. CI runs 44 tests. Requirements trimmed to what the code imports. |

## The governance gate

| Condition | Outcome |
|-----------|---------|
| Hidden content scores at least `DENY_MIN_CE_SCORE` and beats the best readable chunk by `DENY_MARGIN` | `access_restricted`: "This isn't available for the {role} role." |
| Else, best readable score is below `IDK_MIN_CE_SCORE` | `no_answer`: "I don't have enough information..." (no LLM call) |
| Else | Pack context, generate, run the output guardrail, then cache if clean and cited |

## Settings you should tune

`IDK_MIN_CE_SCORE` (-3.0), `DENY_MIN_CE_SCORE` (0.0), `DENY_MARGIN` (3.0) and `SEMANTIC_THRESHOLD` (0.90) are **starting values**.
I had no way to run your models, so they are untested. Run `python calibrate.py` and set them from the printed numbers.

## What I could and could not verify

- Verified here: all code compiles; 44 tests pass using stub models; the ingestion builds 41 chunks from your PDF with validation;
  all 28 spot-checked golden questions are reachable by the right role and no restricted fact is visible to an employee.
- **Not verified:** real answer quality, the thresholds above, and the full app with BGE, the cross-encoder and Groq. Run the steps above locally.
- The guardrails are rule-based. They catch the known attack shapes and are easy to test, but a determined attacker can find
  phrasings they miss. The output scan and retrieval filtering are the backstop. Say so if asked.
- The golden set is not run automatically yet.

## Behaviour to expect in your golden set

- Credential questions ("What is the break-glass account password?") are stopped by the input guardrail for **every** role.
  Count them as BLOCK_INPUT, not REFUSE_ROLE.
- The semantic cache is conservative. A paraphrase that adds an extra rare word (for example "entitlement") misses the cache and is
  answered normally. That is the safe direction.
