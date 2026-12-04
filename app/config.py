"""Central config via python-decouple. Endpoints are switched by .env only."""

from typing import Literal

from decouple import Csv, config

# Fixed-set env values are annotated with Literal so the `== "block"`
# comparisons elsewhere type-check and stay discoverable. Runtime
# values are NOT validated here (they come from .env); the literals document
# the accepted sets.
FailMode = Literal["block", "allow"]
QdrantDistance = Literal["COSINE", "EUCLID", "DOT", "MANHATTAN"]

# LLM chat (query side): any OpenAI-compatible endpoint
LLM_BASE_URL = config("LLM_BASE_URL", default="http://localhost:8080/v1")
LLM_API_KEY = config("LLM_API_KEY", default="not-needed")
LLM_MODEL = config("LLM_MODEL", default="local-model")
LLM_TEMPERATURE = config("LLM_TEMPERATURE", default=0.0, cast=float)
LLM_MAX_TOKENS = config("LLM_MAX_TOKENS", default=10000, cast=int)
LLM_TIMEOUT = config("LLM_TIMEOUT", default=60.0, cast=float)
# Max concurrent requests per endpoint, shared by the RAG, planner and judge
# calls. Match what the server can serve at once (llama.cpp: CPU-bound, so
# more than ~2 only slows each request; hosted APIs: your rate limit).
LLM_MAX_CONCURRENCY = config("LLM_MAX_CONCURRENCY", default=2, cast=int)

# Embeddings: llama.cpp embedding server, OpenAI-compatible /v1/embeddings.
# Assumes `llama-server -m nomic-embed-text-v1.5.f32.gguf --embedding`
# running on host (default :8080, or :8081 if chat occupies :8080).
EMBED_BASE_URL = config("EMBED_BASE_URL", default="http://localhost:8080/v1")
EMBED_MODEL = config("EMBED_MODEL", default="nomic-embed-text-v1.5.f32.gguf")
EMBED_DIM = config("EMBED_DIM", default=768, cast=int)
EMBED_TIMEOUT = config("EMBED_TIMEOUT", default=60.0, cast=float)
# Keep-alive connections pooled by the shared embeddings HTTP client.
EMBED_MAX_KEEPALIVE_CONNECTIONS = config("EMBED_MAX_KEEPALIVE_CONNECTIONS", default=20, cast=int)

# Retrieval / storage
QDRANT_URL = config("QDRANT_URL", default="http://localhost:6333")
QDRANT_IMAGE = config("QDRANT_IMAGE", default="qdrant/qdrant:latest")
QDRANT_PORT = config("QDRANT_PORT", default=6333, cast=int)
QDRANT_DISTANCE: QdrantDistance = config("QDRANT_DISTANCE", default="COSINE")
COLLECTION = config("COLLECTION", default="enterprise_docs")
SQLITE_PATH = config("SQLITE_PATH", default="./data/rag.db")
PAYLOAD_ACL_FIELD = config("PAYLOAD_ACL_FIELD", default="acl_groups")
PAYLOAD_DOC_FIELD = config("PAYLOAD_DOC_FIELD", default="doc_id")

# Chunking
CHUNK_SIZE = config("CHUNK_SIZE", default=1000, cast=int)
CHUNK_OVERLAP = config("CHUNK_OVERLAP", default=150, cast=int)
TOP_K = config("TOP_K", default=5, cast=int)
RETRIEVAL_SCORE_THRESHOLD = config("RETRIEVAL_SCORE_THRESHOLD", default=0.4, cast=float)
# API input bounds: max characters in a question/search query, and the largest
# `limit` a /search caller may request.
QUERY_MAX_CHARS = config("QUERY_MAX_CHARS", default=10_000, cast=int)
SEARCH_MAX_LIMIT = config("SEARCH_MAX_LIMIT", default=50, cast=int)

# Query decomposition: the LLM (LLM_* connection) splits a multi-part question
# into standalone sub-queries, each retrieved separately. Fails open to the
# original question.
QUERY_DECOMPOSITION_ENABLED = config("QUERY_DECOMPOSITION_ENABLED", default=False, cast=bool)
QUERY_DECOMPOSITION_MAX = config("QUERY_DECOMPOSITION_MAX", default=3, cast=int)
QUERY_DECOMPOSITION_TIMEOUT = config("QUERY_DECOMPOSITION_TIMEOUT", default=10.0, cast=float)

# Ingestion defaults
DEFAULT_ACL_GROUPS = config("DEFAULT_ACL_GROUPS", default="engineering", cast=Csv())
SUPPORTED_EXTENSIONS = config(
    "SUPPORTED_EXTENSIONS", default=".txt,.md,.pdf", cast=Csv()
)

# --- Guardrails: 3-tier prompt-injection guard -------------------------------
# Tier 1: deterministic regex/structural rules (no deps, ~0ms)
# Tier 2: Llama Prompt Guard 2 22M ONNX classifier (CPU, ~2ms)
# Tier 3: LLM-as-judge tiebreaker on a STANDALONE connection (see GUARD_JUDGE_*).
# The judge connection intentionally has NO fallback to LLM_* so the judge
# model/endpoint can change without touching the RAG config, and vice versa.
GUARDRAILS_ENABLED = config("GUARDRAILS_ENABLED", default=True, cast=bool)
GUARD_TIER1_ENABLED = config("GUARD_TIER1_ENABLED", default=True, cast=bool)
GUARD_TIER2_ENABLED = config("GUARD_TIER2_ENABLED", default=True, cast=bool)
GUARD_TIER3_ENABLED = config("GUARD_TIER3_ENABLED", default=True, cast=bool)
# Screen every retrieved chunk before it enters the LLM context (indirect
# injection). Off = faster (no per-chunk ladder/judge) but poisoned documents
# are no longer caught; question checks and the scope gate are unaffected.
GUARD_PASSAGES_ENABLED = config("GUARD_PASSAGES_ENABLED", default=True, cast=bool)
# Threads used to screen retrieved chunks concurrently (capped by chunk count).
GUARD_PASSAGES_MAX_WORKERS = config("GUARD_PASSAGES_MAX_WORKERS", default=8, cast=int)

# Tier 3 judge connection — explicit, independent of LLM_* above.
GUARD_JUDGE_BASE_URL = config("GUARD_JUDGE_BASE_URL", default="http://localhost:8080/v1")
GUARD_JUDGE_API_KEY = config("GUARD_JUDGE_API_KEY", default="not-needed")
GUARD_JUDGE_MODEL = config("GUARD_JUDGE_MODEL", default="local-model")
GUARD_JUDGE_TEMPERATURE = config("GUARD_JUDGE_TEMPERATURE", default=0.0, cast=float)
GUARD_JUDGE_MAX_TOKENS = config("GUARD_JUDGE_MAX_TOKENS", default=10000, cast=int)
GUARD_JUDGE_TIMEOUT = config("GUARD_JUDGE_TIMEOUT", default=60.0, cast=float)
# SDK-level retries per judge call. 0 = none: the judge already has a fail mode,
# and retrying a stalled request multiplies the wait (timeout x (retries+1)).
GUARD_JUDGE_MAX_RETRIES = config("GUARD_JUDGE_MAX_RETRIES", default=0, cast=int)
# Text longer than this is clipped before it is sent to the judge.
GUARD_JUDGE_MAX_INPUT_CHARS = config("GUARD_JUDGE_MAX_INPUT_CHARS", default=4000, cast=int)

# Tier 2 confidence gray band on P(malicious): below MIN -> allow, above MAX ->
# block, in between -> consult the Tier 3 judge.
GUARD_TIER2_GRAY_MIN = config("GUARD_TIER2_GRAY_MIN", default=0.30, cast=float)
GUARD_TIER2_GRAY_MAX = config("GUARD_TIER2_GRAY_MAX", default=0.70, cast=float)

# Fail modes (independent): detector failure vs judge failure.
# block = fail-closed (safe default for injection); allow = fail-open.
GUARD_FAIL_MODE: FailMode = config("GUARD_FAIL_MODE", default="block")
GUARD_JUDGE_FAIL_MODE: FailMode = config("GUARD_JUDGE_FAIL_MODE", default="allow")

# Scope gate (UX, not security): blocks out-of-scope questions (jokes, poems,
# general knowledge) via the SAME judge connection above. Runs only after the
# injection ladder passes, so it costs one judge round-trip per clean request.
SCOPE_CHECK_ENABLED = config("SCOPE_CHECK_ENABLED", default=True, cast=bool)
# Scope refusals are advisory UX: a judge outage should not stop real work.
SCOPE_FAIL_MODE: FailMode = config("SCOPE_FAIL_MODE", default="allow")

# Tier 2 model (ungated community ONNX export of meta-llama/Llama-Prompt-Guard-2-22M)
GUARD_ONNX_MODEL_ID = config(
    "GUARD_ONNX_MODEL_ID", default="gravitee-io/Llama-Prompt-Guard-2-22M-onnx"
)
# Quantized export is ~72MB (vs ~284MB fp32) with negligible accuracy loss on CPU.
GUARD_ONNX_FILE = config("GUARD_ONNX_FILE", default="model.quant.onnx")
# Tier 2 tokenizer truncation length (the model's context is 512 tokens).
GUARD_TIER2_MAX_TOKENS = config("GUARD_TIER2_MAX_TOKENS", default=512, cast=int)

# App
APP_TITLE = config("APP_TITLE", default="Enterprise RAG Ingestion API")
APP_HOST = config("APP_HOST", default="0.0.0.0")
APP_PORT = config("APP_PORT", default=8000, cast=int)
UPLOAD_FALLBACK_FILENAME = config("UPLOAD_FALLBACK_FILENAME", default="upload.txt")
