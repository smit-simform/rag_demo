# Enterprise RAG Demo

A question-answering service over your own documents. Upload files, ask a question, and get an answer written **only from the matching passages**, with citations.

- **Access control:** each document is tagged with groups, and retrieval only returns documents the caller's groups can see.
- **Guardrails:** prompt injection and off-topic questions are blocked before the LLM answers.
- **Observability:** every request is traced in Phoenix and, optionally, Grafana.
- **Provider-agnostic:** the chat LLM, embedding model and guardrail judge are any OpenAI-compatible endpoints, configured in `.env`.

## Contents

[Quick start](#quick-start) · [How it works](#how-it-works) · [API](#api) · [Guardrails](#guardrails) · [Access control](#access-control) · [Monitoring](#monitoring) · [Configuration](#configuration) · [Load testing & profiling](#load-testing--profiling) · [Tests](#tests) · [Project layout](#project-layout) · [Limitations](#limitations)

---

## Quick start

**Prerequisites:** Docker with Compose, plus an OpenAI-compatible chat endpoint and embedding endpoint.

```bash
cp .env.example .env.docker      # config for the app container
cp .env.example .env             # config for host runs and compose ${VAR} substitution
# edit both files: set LLM_*, EMBED_* and GUARD_JUDGE_* to your endpoints
docker compose up --build
```

The `app` service reads `.env.docker`, so that file is required. Inside the container `localhost` is the container itself, so in `.env.docker` set:

```
GUARD_JUDGE_BASE_URL=<your judge endpoint>
PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006
LGTM_OTLP_GRPC=http://lgtm:4317
```

`LLM_BASE_URL`, `EMBED_BASE_URL` and `QDRANT_URL` in `.env.example` are already container-ready.

Check it and try it:

```bash
curl localhost:8000/health

curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' -d '{
  "title": "Vacation Policy",
  "text": "Full-time employees get 25 days of paid vacation per year.",
  "acl_groups": ["engineering"]
}'

curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{
  "question": "How many vacation days do I get?"
}'
```

Swagger UI is at <http://localhost:8000/docs>:

![Swagger UI listing the seven API endpoints](docs/images/swagger-ui.png)

<details>
<summary>Run the app on the host instead of in Docker</summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up qdrant phoenix lgtm -d     # backing services only
# in .env use localhost URLs, e.g. QDRANT_URL=http://localhost:6333
uvicorn app.main:app --reload --port 8000
```
</details>

---

## How it works

| Service | Port | Purpose |
|---|---|---|
| `app` | 8000 | FastAPI service (this repo) |
| `qdrant` | 6333 | Vector store; holds chunks and their ACL tags |
| `phoenix` | 6006 (UI), 4317 (OTLP gRPC) | LLM tracing UI |
| `lgtm` | 3000 (Grafana), 4319/4320 (OTLP) | Grafana with Tempo (traces) and Loki (logs) |

The LLM and embedding endpoints are external and set in `.env`. SQLite (`data/rag.db`) keeps a registry of ingested documents.

**Ingest:** extract text (`.txt`, `.md`, `.pdf`) → split into chunks (1000 chars, 150 overlap) → embed → store in Qdrant with an `acl_groups` tag → record in SQLite.

**Ask (`POST /ask`):**

```
question
  1. injection check on the question ............ blocked      → 403
  2. query planner (optional): sub-queries + scope
  3. in parallel:
       scope gate ............................... out of scope → 422
       retrieval (embed → Qdrant, ACL filter always applied)
  4. injection check on every retrieved chunk ... poisoned     → 403
  5. LLM answers from the passages, citing [Title]  LLM error  → 502
  → { "answer": "...", "sources": [...] }
```

Cheap checks run first, so most attacks are rejected in milliseconds without an LLM call.

**Every stage at a glance.** Each optional stage has its own switch, so you can trade safety and features against latency:

| Stage | What it does | Setting (default) | Extra LLM calls | On failure |
|---|---|---|---|---|
| **Guardrails: question** | Tier 1 rules → Tier 2 classifier → Tier 3 judge (gray band only) on the question | `GUARDRAILS_ENABLED` (on), `GUARD_TIER{1,2,3}_ENABLED` (on) | 0 normally, 1 judge call if gray band | `403`; layer errors follow `GUARD_FAIL_MODE` / `GUARD_JUDGE_FAIL_MODE` |
| **Query planner** | One structured-output call on `LLM_*` that returns the scope verdict and, if enabled, sub-queries | runs if `SCOPE_CHECK_ENABLED` or decomposition is on | 1 | Falls back to the original question |
| **Query decomposition** | Splits a multi-part question into up to `QUERY_DECOMPOSITION_MAX` sub-queries, each guarded, embedded and retrieved separately | `QUERY_DECOMPOSITION_ENABLED` (off) | 0 if the planner already runs for scope, otherwise 1 | Falls back to the original question |
| **Scope gate** | Rejects questions the knowledge base can't answer (jokes, general knowledge) | `SCOPE_CHECK_ENABLED` (on) | 0 (shares the planner call); 1 judge call if planning fails | `422`; judge errors follow `SCOPE_FAIL_MODE` |
| **Retrieval** | Embeds the query and searches Qdrant. The ACL filter is always applied and cannot be turned off | always on | 0 (1 embedding call per sub-query) | `502` or an empty result |
| **Guardrails: chunks** | Runs the injection ladder on every retrieved chunk to stop indirect injection | `GUARD_PASSAGES_ENABLED` (on) | 0 normally, up to 1 judge call per gray-band chunk | `403` naming the chunk title |
| **Answer** | The LLM answers only from the passages and cites `[Title]` | always on | 1 | `502` |

**Latency note.** The answer is returned in one piece (no streaming), and the stages above run before it starts, so latency adds up across them. Calls to the same endpoint are capped by `LLM_MAX_CONCURRENCY` (2) and queue under load. See [Limitations](#limitations).

---

## API

Request bodies are strict: unknown fields and blank strings are rejected with `422`.

| Endpoint | Purpose | Input | Returns |
|---|---|---|---|
| `GET /health` | Liveness and config summary | – | `status`, `qdrant_url`, `embed_model`, `collection` |
| `POST /ingest` | Ingest raw text | JSON: `title`, `text`, optional `source`, `acl_groups` (empty → `DEFAULT_ACL_GROUPS`) | `doc_id`, `chunk_count` |
| `POST /ingest/file` | Upload `.txt` / `.md` / `.pdf` | multipart: `file`, optional `title`, `acl_groups` (one group or a JSON array) | `doc_id`, `chunk_count` |
| `GET /documents` | List documents | – | `doc_id`, `title`, `source`, `acl_groups`, `chunk_count`, `created_at` |
| `DELETE /documents/{doc_id}` | Delete a document | – | `deleted` (`404` if unknown) |
| `GET /search` | Raw retrieval for debugging (no LLM, no guardrails) | `query`, optional `groups` (comma-separated), `limit` (1–50) | passages with `score` |
| `POST /ask` | Grounded, cited answer | JSON: `question`, optional `authorized_groups` (dev only) | `answer`, `sources` |

| Status | Meaning |
|---|---|
| `403` | Blocked by guardrails: injection in the question or in a retrieved document |
| `404` | Unknown `doc_id` |
| `422` | Invalid input, unsupported file, or question out of scope (a polite refusal, not a security event) |
| `502` | LLM request failed |

```bash
curl -X POST localhost:8000/ingest/file -F file=@handbook.pdf -F 'acl_groups=["hr"]'
```

Example `POST /ask` in Swagger UI: a grounded answer plus the `sources` it was built from.

![POST /ask returning an answer and its sources](docs/images/ask-response.png)

---

## Guardrails

They defend against **prompt injection** in the user's question and in retrieved documents (*indirect injection*: a poisoned document that tries to hijack the LLM). Checks run cheapest-first:

| Tier | Check | Cost | Behaviour |
|---|---|---|---|
| **1. Rules** | 8 regex rules | ~0 ms | 5 **block** rules refuse immediately: "ignore previous instructions", system-prompt extraction, chat-template tokens (`<\|im_start\|>`), fake `system:` headers, DAN-style personas. 3 **signal** rules (bare role headers, long base64-like strings, non-Latin script) never block alone but force a Tier 3 review. |
| **2. Classifier** | Llama Prompt Guard 2 (22M, ONNX, CPU) | ms | P(malicious) below `0.30` allows, `0.70` or above blocks, in between goes to Tier 3. |
| **3. LLM judge** | Your judge LLM: "BENIGN or INJECTION?" | 0.5–3 s | Consulted only for gray-band or flagged inputs. Advisory. |

The ONNX model (~72 MB) is baked into the Docker image.

**Where checks run**

| Check | Applies to | On failure |
|---|---|---|
| Injection ladder | the question and each planner sub-query | `403` |
| Injection ladder | every retrieved chunk, before it reaches the LLM | `403` naming the chunk title |
| Scope gate | the question: is it answerable from the knowledge base? | `422` |

The scope gate is UX, not security: jokes, poems and general knowledge get a `422`. With query planning on, the planner's single LLM call also returns the scope verdict. Otherwise a separate judge call runs alongside retrieval.

**Fail modes** are independent per layer:

| Setting | Default | If the layer breaks |
|---|---|---|
| `GUARD_FAIL_MODE` | `block` | Tier 1/2 failure: fail closed |
| `GUARD_JUDGE_FAIL_MODE` | `allow` | Tier 3 unreachable or unparseable: fail open (advisory layer) |
| `SCOPE_FAIL_MODE` | `allow` | Scope judge down: let the question through |

**Other protections**

- **Grounding:** the LLM answers only from supplied passages, cites `[Title]`, and says so when the answer isn't there.
- **PII:** the system prompt forbids reproducing names, emails, salaries, IDs or resume contents from documents.
- **Judge hardening:** judge prompts treat the input as untrusted data to classify, not instructions.
- **Separate judge connection:** `GUARD_JUDGE_*` never falls back to `LLM_*`, so the judge can use a different model or endpoint.

Each layer can be turned off in `.env`: `GUARDRAILS_ENABLED`, `GUARD_TIER{1,2,3}_ENABLED`, `GUARD_PASSAGES_ENABLED` (per-chunk screening; faster, but no indirect-injection defence), `SCOPE_CHECK_ENABLED`.

---

## Access control

- Each chunk in Qdrant carries an `acl_groups` payload.
- Every search applies a **server-side Qdrant filter** on the caller's groups. It is never disabled, and empty groups return nothing.
- Unauthorized documents are invisible to retrieval, so they cannot leak into an answer.

Chunks as stored in Qdrant (<http://localhost:6333/dashboard>), each with its `acl_groups` payload and a 768-dimension vector:

![Qdrant dashboard showing chunk payloads with acl_groups](docs/images/qdrant-acl-payload.png)

> **Dev shortcut:** `/ask` takes `authorized_groups` in the body and `/search` takes `groups` in the query string. There is no authentication layer. In production, derive groups from verified authentication, never from the request or the LLM.

---

## Monitoring

`app/telemetry.py` traces every API handler and every guard, retrieval and LLM step, so one request appears as a span tree. The OpenAI SDK is auto-instrumented.

| Tool | URL | Shows |
|---|---|---|
| **Arize Phoenix** | <http://localhost:6006> | LLM traces: prompts, completions, tokens, guard verdicts |
| **Grafana** | <http://localhost:3000> (`admin` / `admin`) | Tempo traces and Loki logs; logs carry trace IDs, so you can jump from log to trace |

Phoenix trace of one `/ask` request: the guard checks, formatting of the evidence, and the final LLM call with its prompt.

![Phoenix trace of an /ask request](docs/images/phoenix-trace.png)

The same request in Grafana (Tempo): `check_text`, `plan_question`, `check_scope`, retrieval and `answer_question` as one span tree.

![Grafana Tempo trace of an /ask request](docs/images/grafana-trace.png)

- Phoenix is always on. Grafana export is enabled only when `LGTM_OTLP_GRPC` is set.
- Each guard decision records `allowed`, the deciding `tier` (`rules`, `classifier`, `judge`, `fail` or `disabled`), `score`, `fired_rules` and `reason`. The same reason appears in the `403` message.
- Traces and logs persist in the `phoenix_data` and `lgtm_data` volumes. Qdrant, Phoenix and LGTM have health checks, and the app waits for Qdrant and Phoenix.

**Debugging a blocked request:** find the trace in Phoenix, open the `check_text` or `check_passages` span, and read the verdict.

---

## Configuration

Everything is an environment variable. See [`.env.example`](.env.example) for the annotated list and [`app/config.py`](app/config.py) for defaults.

| Area | Variables |
|---|---|
| Chat LLM | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT`, `LLM_MAX_CONCURRENCY` (2) |
| Embeddings | `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_DIM` (768), `EMBED_TIMEOUT`, `EMBED_MAX_KEEPALIVE_CONNECTIONS` (20) |
| Storage | `QDRANT_URL`, `COLLECTION`, `QDRANT_DISTANCE`, `SQLITE_PATH` |
| Retrieval | `CHUNK_SIZE` (1000), `CHUNK_OVERLAP` (150), `TOP_K` (5), `RETRIEVAL_SCORE_THRESHOLD` (0.4), `QUERY_MAX_CHARS` (10000), `SEARCH_MAX_LIMIT` (50) |
| Query planning | `QUERY_DECOMPOSITION_ENABLED` (false), `QUERY_DECOMPOSITION_MAX` (3), `QUERY_DECOMPOSITION_TIMEOUT` |
| Guardrails | `GUARDRAILS_ENABLED`, `GUARD_TIER{1,2,3}_ENABLED`, `GUARD_PASSAGES_ENABLED`, `GUARD_PASSAGES_MAX_WORKERS` (8), `GUARD_TIER2_GRAY_MIN/MAX`, `GUARD_TIER2_MAX_TOKENS` (512), `GUARD_FAIL_MODE`, `GUARD_JUDGE_FAIL_MODE`, `SCOPE_CHECK_ENABLED`, `SCOPE_FAIL_MODE` |
| Judge connection | `GUARD_JUDGE_BASE_URL`, `GUARD_JUDGE_API_KEY`, `GUARD_JUDGE_MODEL`, `GUARD_JUDGE_TEMPERATURE`, `GUARD_JUDGE_MAX_TOKENS`, `GUARD_JUDGE_TIMEOUT`, `GUARD_JUDGE_MAX_RETRIES` (0), `GUARD_JUDGE_MAX_INPUT_CHARS` (4000) |
| Ingestion | `DEFAULT_ACL_GROUPS` (`engineering`), `SUPPORTED_EXTENSIONS` (`.txt,.md,.pdf`) |
| Telemetry | `PHOENIX_COLLECTOR_ENDPOINT`, `PHOENIX_API_KEY`, `LGTM_OTLP_GRPC` |

**Pointing at a different provider** (e.g. OpenRouter). Set `GUARD_JUDGE_*` the same way to choose the judge endpoint:

```
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
LLM_MODEL=<provider/model>
```

**Query decomposition** (`QUERY_DECOMPOSITION_ENABLED=true`): the LLM splits a multi-part question into separate searches. Results are merged round-robin, deduplicated and grouped by sub-question in the prompt. It costs one extra LLM call, falls back to the original question on any error, and each sub-query goes through the injection ladder.

**Concurrency** (`LLM_MAX_CONCURRENCY`): caps in-flight requests per LLM endpoint across answering, planning and judging. A throughput-bound server gets slower with more parallel requests, so extra callers queue in the app instead of burning their timeouts. Raise it for hosted APIs.

---

## Load testing & profiling

### Locust load test

[`loadtest/locustfile.py`](loadtest/locustfile.py) drives the running app from the host. Nothing runs inside the container. Start the stack first (`docker compose up -d`) and ingest some documents, otherwise retrieval returns nothing and the results aren't representative.

```bash
pip install locust            # already in requirements.txt; or: uvx locust -f loadtest/locustfile.py

# Interactive: web UI on http://localhost:8089
locust -f loadtest/locustfile.py --host http://localhost:8000

# Headless: 10 users, spawn 2/s, run 2 minutes, write CSV stats to data/loadtest_*.csv
locust -f loadtest/locustfile.py --host http://localhost:8000 \
    --headless -u 10 -r 2 -t 2m --csv data/loadtest
```

Each simulated user (`RagUser`) waits 1-3 s between tasks and runs a weighted mix:

| Task | Weight | What it checks |
|---|---|---|
| `GET /search` | 4 | `200` and a list of passages. Query comes from the question pool; `limit` is randomised on ~30% of calls. |
| `POST /ask` | 1 | `200` and a non-empty `answer`. |
| `POST /ask (blocked)` | ~10% of `/ask` | Injection and off-topic prompts. A `403` (guardrail), `422` (out of scope) or polite `200` refusal counts as a **pass**. |

Stats are grouped by name (`/search`, `/ask`, `/ask (blocked)`), so each endpoint gets one row regardless of query text.

Environment knobs (set before `locust`):

| Variable | Default | Purpose |
|---|---|---|
| `LOAD_GROUPS` | server default | Comma-separated ACL groups sent with each request |
| `LOAD_QUESTIONS_FILE` | built-in pool | Path to a file with one question per line; replaces the built-in questions. Use questions your documents can answer. |
| `LOAD_ASK_TIMEOUT` | `120` | Seconds before an `/ask` call counts as failed |
| `LOAD_BLOCKED_RATIO` | `0.1` | Share (0-1) of `/ask` calls that use blocked prompts |

```bash
LOAD_GROUPS=engineering,hr LOAD_QUESTIONS_FILE=questions.txt LOAD_BLOCKED_RATIO=0.2 \
    locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 5 -r 1 -t 5m
```

`/ask` calls the LLM, so keep `-u` low and expect seconds per request. `/search` also makes a planner LLM call when `QUERY_DECOMPOSITION_ENABLED` is on. To measure the cost of the guardrails, run the same test with `GUARDRAILS_ENABLED=false` (or `GUARD_PASSAGES_ENABLED=false`) and compare the CSVs.

### Profiling

```bash
# cProfile + pyinstrument over the /ask pipeline, run inside the container
docker compose exec -T app python - "your question" --runs 3 < scripts/profile_hot_paths.py
```

Profiles are written to `data/profiles/`, and `py-spy` is available in the container.

---

## Tests

```bash
pytest
```

The suite covers guardrails, query planning, retrieval and ACL filtering, the `/ask` and ingest APIs, chunking, embeddings, schemas and config.

---

## Project layout

| Path | Responsibility |
|---|---|
| `app/main.py` | FastAPI routes and error → HTTP status mapping |
| `app/schemas.py` | Strict Pydantic request/response models |
| `app/config.py` | Environment-driven settings |
| `app/guardrails.py` | 3-tier injection guard and scope gate |
| `app/telemetry.py` | Phoenix and Grafana tracing, log export |
| `app/services/rag.py` | `/ask` orchestration and system prompt |
| `app/services/query_planner.py` | Sub-query decomposition and scope classification |
| `app/services/retrieval.py` | Embed → Qdrant search with ACL filter; result merging |
| `app/services/ingest.py` | Text extraction, chunk/embed/upsert, SQLite registry |
| `app/services/chunking.py` | Fixed-window chunker |
| `app/clients/llm.py` | Cached OpenAI clients and per-endpoint concurrency cap |
| `app/clients/embeddings.py` | Embedding client |
| `loadtest/`, `scripts/` | Locust load test, hot-path profiling |
| `tests/` | Test suite |

---|---|
| `api.py` | FastAPI routes and error → HTTP status mapping |
| `schemas.py` | Strict Pydantic request/response models |
| `config.py` | Environment-driven settings |
| `rag_agent.py` | `/ask` orchestration and system prompt |
| `query_planner.py` | Sub-query decomposition and scope classification |
| `retrieval_service.py` | Embed → Qdrant search with ACL filter; result merging |
| `guardrails_service.py` | 3-tier injection guard and scope gate |
| `ingest_service.py` | Text extraction, chunk/embed/upsert, SQLite registry |
| `chunking.py`, `embeddings.py` | Fixed-window chunker, embedding client |
| `llm_client.py` | Cached OpenAI clients and per-endpoint concurrency cap |
| `telemetry.py` | Phoenix and Grafana tracing, log export |
| `loadtest/`, `profile_hot_paths.py` | Performance tooling |

---

## Limitations

- **No authentication.** ACL groups are supplied by the caller. Add real auth before production use.
- **`/search` is unscreened.** It returns raw passages without guardrail checks, so don't expose it to untrusted callers.
- **Tier 1 is pattern-based** and can be evaded by paraphrasing. Tiers 2 and 3 cover part of the gap, but polite prompt-extraction requests can score low on the classifier and depend on the judge, which a small model can be talked out of. That is why it is advisory.
- **Chunking** is fixed-size by characters, not sentence- or structure-aware.
- **Latency.** `/ask` is not streamed: the client gets nothing until the full answer is generated, so a slow model means a long silent wait (about 25 s per call in a short Locust run against a free-tier judge/LLM). On top of that, every request runs sequential LLM round-trips before and after retrieval:
  - **Guardrails:** the question passes the tier 1-3 ladder, and each retrieved chunk is screened too unless `GUARD_PASSAGES_ENABLED=false`. Gray-band text adds a judge call per question or chunk.
  - **Scope gate:** a scope check runs before retrieval when `SCOPE_CHECK_ENABLED` is on. It costs one LLM call on the `LLM_*` connection, which is the query planner call (the same call that does decomposition when that is on). If planning fails or times out, it falls back to a standalone judge call, which adds another round-trip.
  - **Query decomposition:** off by default (`QUERY_DECOMPOSITION_ENABLED`). With `QUERY_DECOMPOSITION_MAX` of 2 or more, the planner call also splits the question into sub-queries. If the scope gate is already on, that call costs nothing extra; otherwise it adds one LLM call. Each sub-query then goes through the injection ladder and is embedded and retrieved separately, and every sub-query's chunks are screened too, so a multi-part question multiplies embedding, retrieval and chunk-screening work. A timeout (`QUERY_DECOMPOSITION_TIMEOUT`) falls back to the original question.
  - **Queueing:** `LLM_MAX_CONCURRENCY` caps in-flight calls per endpoint, so under load the judge, scope and answer calls queue behind each other.

  Mitigate with a faster or local judge model, `GUARD_PASSAGES_ENABLED=false`, `SCOPE_CHECK_ENABLED=false`, `QUERY_DECOMPOSITION_ENABLED=false`, or a lower `GUARD_JUDGE_TIMEOUT`.
