"""Central config via python-decouple. Switch llama.cpp <-> OpenRouter by .env only."""

from decouple import Csv, config

# LLM chat (query side; ingestion doesn't call it, but kept OpenRouter-ready)
LLM_PROVIDER = config("LLM_PROVIDER", default="llamacpp")
LLM_BASE_URL = config("LLM_BASE_URL", default="http://localhost:8080/v1")
LLM_API_KEY = config("LLM_API_KEY", default="not-needed")
LLM_MODEL = config("LLM_MODEL", default="local-model")
LLM_TEMPERATURE = config("LLM_TEMPERATURE", default=0.0, cast=float)
LLM_MAX_TOKENS = config("LLM_MAX_TOKENS", default=50000, cast=int)
OPENROUTER_REFERER = config("OPENROUTER_REFERER", default="")
OPENROUTER_TITLE = config("OPENROUTER_TITLE", default="")

# Embeddings: llama.cpp embedding server, OpenAI-compatible /v1/embeddings.
# Assumes `llama-server -m nomic-embed-text-v1.5.f32.gguf --embedding`
# running on host (default :8080, or :8081 if chat occupies :8080).
EMBED_BASE_URL = config("EMBED_BASE_URL", default="http://localhost:8080/v1")
EMBED_MODEL = config("EMBED_MODEL", default="nomic-embed-text-v1.5.f32.gguf")
EMBED_DIM = config("EMBED_DIM", default=768, cast=int)
EMBED_TIMEOUT = config("EMBED_TIMEOUT", default=60.0, cast=float)

# Retrieval / storage
QDRANT_URL = config("QDRANT_URL", default="http://localhost:6333")
QDRANT_IMAGE = config("QDRANT_IMAGE", default="qdrant/qdrant:latest")
QDRANT_PORT = config("QDRANT_PORT", default=6333, cast=int)
QDRANT_DISTANCE = config("QDRANT_DISTANCE", default="COSINE")
COLLECTION = config("COLLECTION", default="enterprise_docs")
SQLITE_PATH = config("SQLITE_PATH", default="./data/rag.db")
PAYLOAD_ACL_FIELD = config("PAYLOAD_ACL_FIELD", default="acl_groups")
PAYLOAD_DOC_FIELD = config("PAYLOAD_DOC_FIELD", default="doc_id")

# Chunking
CHUNK_SIZE = config("CHUNK_SIZE", default=1000, cast=int)
CHUNK_OVERLAP = config("CHUNK_OVERLAP", default=150, cast=int)
TOP_K = config("TOP_K", default=5, cast=int)

# Ingestion defaults
DEFAULT_ACL_GROUPS = config("DEFAULT_ACL_GROUPS", default="engineering", cast=Csv())
SUPPORTED_EXTENSIONS = config(
    "SUPPORTED_EXTENSIONS", default=".txt,.md,.pdf", cast=Csv()
)

# App
APP_TITLE = config("APP_TITLE", default="Enterprise RAG Ingestion API")
APP_HOST = config("APP_HOST", default="0.0.0.0")
APP_PORT = config("APP_PORT", default=8000, cast=int)
UPLOAD_FALLBACK_FILENAME = config("UPLOAD_FALLBACK_FILENAME", default="upload.txt")
