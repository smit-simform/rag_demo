"""Global test constants — single source, loaded from .env via python-decouple.

Production code reads `config.py`; tests read this module so no URL,
model name, port, or tuning constant is scattered across test files.
Override any value in `.env`; tests follow automatically.
"""

from decouple import Csv
from decouple import config as env

# Service URLs / models (mirror .env keys)
TEST_LLM_BASE_URL = env("LLM_BASE_URL", default="http://localhost:8080/v1")
TEST_LLM_API_KEY = env("LLM_API_KEY", default="not-needed")
TEST_LLM_MODEL = env("LLM_MODEL", default="local-model")

TEST_EMBED_BASE_URL = env("EMBED_BASE_URL", default="http://localhost:8080/v1")
TEST_EMBED_MODEL = env("EMBED_MODEL", default="nomic-embed-text-v1.5.f32.gguf")
TEST_EMBED_DIM = env("EMBED_DIM", default=768, cast=int)
TEST_EMBED_TIMEOUT = env("EMBED_TIMEOUT", default=60.0, cast=float)

TEST_QDRANT_URL = env("QDRANT_URL", default="http://localhost:6333")
TEST_QDRANT_PORT = env("QDRANT_PORT", default=6333, cast=int)
TEST_COLLECTION = env("COLLECTION", default="enterprise_docs")

TEST_CHUNK_SIZE = env("CHUNK_SIZE", default=1000, cast=int)
TEST_CHUNK_OVERLAP = env("CHUNK_OVERLAP", default=150, cast=int)

TEST_DEFAULT_ACL_GROUPS = env("DEFAULT_ACL_GROUPS", default="engineering", cast=Csv())
TEST_SUPPORTED_EXTENSIONS = env(
    "SUPPORTED_EXTENSIONS", default=".txt,.md,.pdf", cast=Csv()
)

TEST_APP_TITLE = env("APP_TITLE", default="Enterprise RAG Ingestion API")
TEST_APP_PORT = env("APP_PORT", default=8000, cast=int)

TEST_OPENROUTER_URL = env("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# Expected builtin defaults (used only by test_config defaults test).
# Kept here — not scattered — must match config.py fallbacks.
EXPECTED_DEFAULTS = {
    "LLM_BASE_URL": "http://localhost:8080/v1",
    "LLM_API_KEY": "not-needed",
    "EMBED_MODEL": "nomic-embed-text-v1.5.f32.gguf",
    "EMBED_DIM": 768,
    "EMBED_TIMEOUT": 60.0,
    "QDRANT_URL": "http://localhost:6333",
    "QDRANT_PORT": 6333,
    "CHUNK_SIZE": 1000,
    "CHUNK_OVERLAP": 150,
    "DEFAULT_ACL_GROUPS": ["engineering"],
    "APP_PORT": 8000,
}
