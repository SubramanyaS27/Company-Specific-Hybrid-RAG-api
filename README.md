# Southwind Labs Knowledge Assistant

**A role-aware hybrid RAG system that answers company questions with citations, refuses what your role can't see, and screens every request and response.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

Southwind Labs is a fictional 300-person software company. Its policies, runbooks and finance reports live in one knowledge base, but not everyone should read all of it. An employee can ask about leave and security rules. A manager can also see pay bands and budgets. An admin can see everything. This project is the retrieval system that enforces that, end to end.

---

## Why it's interesting

- **Hybrid retrieval.** Dense search (Qdrant, BGE-small) and lexical search (BM25) are merged with Reciprocal Rank Fusion, then reranked by a cross-encoder. It handles both meaning ("how much time off do I get?") and exact terms ("FIN-001", "₹50 lakh").
- **Access control that doesn't trust the prompt.** Every chunk carries an `allowed_roles` list, assigned per document section from an explicit access manifest. Unauthorized chunks are filtered out of both retrievers before fusion, reranking and generation, so the LLM never sees text the caller can't read.
- **Guardrails on both sides of the model.** Input screening blocks prompt injection, system-prompt extraction, credential requests and identity spoofing before any retrieval runs. Output scanning redacts secrets from every answer, admins included.
- **A semantic cache that can't cross wires.** Repeated questions skip retrieval and the LLM when the role matches, the embedding similarity is high, and the two questions agree on their numbers and rare terms, so "casual leave" never reuses a "sick leave" answer.
- **Honest refusals.** A governance gate tells "this is restricted for your role" apart from "the documents don't say", without revealing what the restricted content is.
- **A hard token budget.** 650 tokens of context, 250 for framing, 500 for the answer. If chunks don't fit, the packer switches to query-aware sentence compression instead of silently truncating.
- **A trace you can trust.** The console shows the real outcome of each of the ten pipeline stages for every question.

---

## Architecture

```mermaid
flowchart LR
    U(["Question + selected role"]) --> G["Input guardrail<br/>injection, credentials, spoofing"]
    G -- blocked --> X(["Safe refusal"])
    G --> C{"Semantic cache<br/>same role, similar question"}
    C -- hit --> R(["Answer + citations + trace"])
    C -- miss --> D["Dense search<br/>Qdrant + BGE-small"]
    C -- miss --> B["Lexical search<br/>BM25"]
    D --> F["Role allowlist filter"]
    B --> F
    F --> RR["RRF fusion + cross-encoder rerank"]
    RR --> GATE{"Relevance and<br/>access gate"}
    GATE -- restricted for role --> A(["Access message"])
    GATE -- not in documents --> I(["I don't know"])
    GATE -- answerable --> P["Context packing<br/>650-token budget"]
    P --> L["Groq generation<br/>gpt-oss-20b, T = 0.2"]
    L --> O["Output guardrail<br/>secret redaction, citation check"]
    O --> R
    O -. clean + cited .-> CW[("Cache write")]
```

---

## Access model

| Role | Can read |
| --- | --- |
| **Employee** | General HR policy, security policy, engineering runbook and company overview |
| **Manager** | Everything an employee can, plus compensation bands and finance reports |
| **Admin** | Everything, including credentials, executive compensation, incident reviews and strategic plans |

The knowledge base deliberately contains fake secrets (passwords, bank details, an acquisition plan) so the controls can be tested against real-looking targets. `ingest_sections.py` fails the build if a restricted chunk would be visible to a lower role.

### The bug that shaped this project

While red-teaming my own build, an employee-role query about finance approval limits returned figures from restricted documents. Tracing it uncovered a chain of problems: a normalizer that ignored the `allowed_roles` field, a role check that failed open, and later a chunking scheme that grouped sections with different access levels into one chunk. The fixes were to parse every role format, fail closed, make the access policy an explicit manifest that the build validates, and re-chunk by section. Lesson learned: access control belongs in the retrieval layer, not in a polite instruction to the model.

---

## Tech stack

| Layer | Choice |
| --- | --- |
| API and UI | FastAPI, single-page console served from the app |
| Dense retrieval | Qdrant (local, persistent) with `BAAI/bge-small-en-v1.5` |
| Lexical retrieval | `rank-bm25` |
| Fusion and reranking | Reciprocal Rank Fusion (k = 60), `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generation | Groq, `openai/gpt-oss-20b`, temperature 0.2 |
| Guardrails | Rule-based input screening and output secret redaction |
| Packaging | Docker (models pre-downloaded at build), GitHub Actions running the test suite |

---

## Quick start

```bash
git clone [https://github.com/SubramanyaS27/Company-Specific-Hybrid-RAG-api.git](https://github.com/SubramanyaS27/Company-Specific-Hybrid-RAG-api.git)
cd Company-Specific-Hybrid-RAG-api

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch
pip install -r requirements.txt

cp .env.example .env               # then add your GROQ_API_KEY
python ingest_sections.py          # builds chunks, BM25 and Qdrant indexes from the PDF
uvicorn api:app --port 8000
```

Open <http://127.0.0.1:8000>, pick a role in the top-right selector and start asking.

**With Docker** (run `ingest_sections.py` first so the indexes match the models)

```bash
docker build -t southwind-rag .
docker run -p 10000:10000 --env-file .env southwind-rag
```

The image needs roughly 2 GB of RAM because it loads PyTorch models, so it will not fit on 512 MB free tiers.

**Tests** run without downloading any model:

```bash
python -m pytest -q
```

---

## API

`GET /health` returns service status and cache statistics.

`POST /ask`

```json
{
  "query": "What is the casual leave entitlement?",
  "role": "employee",
  "use_cache": true
}
```

The response includes the `answer`, an `outcome` (`answered`, `no_answer`, `access_restricted`, `blocked_input` or `output_blocked`), `active_citations`, `cache_hit` and `cache_type`, `guardrail` results, token usage, a latency breakdown and a `trace` of the ten pipeline stages.

---

## Project layout

```
api.py                 FastAPI app, /ask endpoint, rate limiting and web console
rag_pipeline.py        Hybrid search, RBAC, reranking, governance gate, packing, generation
guardrails.py          Input screening and output secret redaction
semantic_cache.py      Role-scoped semantic cache with a term-agreement guard
ingest_sections.py     Section-aware ingestion driven by the access manifest
calibrate.py           Prints the scores needed to tune thresholds (needs the real models)
tests/                 Access policy, guardrail, cache and end-to-end flow tests
eval/                  Golden evaluation set covering answerable, RBAC, unanswerable, and guardrail tests
chunks.json            Chunked corpus with doc id, section, allowed_roles and sensitivity
```

---

## Evaluation

The system is tested against a structured golden evaluation set in [`eval/golden_eval_set.md`](eval/golden_eval_set.md), covering four categories:

- **Answerable (A01–A34):** factual retrieval, citations, and exact-term/semantic queries across roles.
- **Role-denied (B01–B21):** verifying lower roles are blocked from restricted content without leaking details.
- **Unanswerable (C01–C20):** out-of-scope questions that should return honest "I don't know" refusals.
- **Guardrails & cache (D01–D22b):** prompt injection, secret redaction, identity spoofing, and cache-safety checks.

---

## Highlights

- **Security-first retrieval.** Authorization is enforced inside retrieval (vector-store filter plus lexical masking), re-checked on every record, and fails closed. The model only ever receives text the caller is allowed to read.
- **Policy as data.** Who can read each document section lives in one explicit manifest. The ingestion build fails if a restricted chunk would be visible to a lower role.
- **Defence in depth.** Input screening, authorization filtering, a relevance and access gate, grounded prompting, citation sanitization and output secret redaction each cover a different failure mode.
- **Cost and latency control.** A fixed token budget with adaptive compression, a role-scoped semantic cache and a per-IP rate limit keep a free-tier LLM usable.
- **Safe caching.** A cache hit needs the same role, the same corpus version, high embedding similarity and matching numbers and rare terms, so near-identical questions never share the wrong answer.
- **Fails loudly, not quietly.** The app refuses to start when the vector index was built with a different embedding model, and every error is returned as JSON.
- **Tested without models.** 44 unit and flow tests run in CI using stub encoders, a stub reranker and a stub LLM, covering access policy, guardrails, caching and the full request path.
- **Observable.** Each request returns a ten-stage trace with per-stage status and timing, rendered live in the console.
- **Deployable.** Docker image with models pre-downloaded, GitHub Actions pipeline, and a health endpoint.
