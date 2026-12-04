"""Config tests — python-decouple based, endpoint switch by env only."""

from tests.constants import EXPECTED_DEFAULTS


def test_config_defaults_for_local_llamacpp(monkeypatch):
    for k in [
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "EMBED_BASE_URL",
        "EMBED_MODEL",
        "EMBED_DIM",
        "EMBED_TIMEOUT",
        "QDRANT_URL",
        "QDRANT_PORT",
        "COLLECTION",
        "SQLITE_PATH",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "DEFAULT_ACL_GROUPS",
        "SUPPORTED_EXTENSIONS",
        "APP_TITLE",
        "APP_HOST",
        "APP_PORT",
    ]:
        monkeypatch.delenv(k, raising=False)
    import importlib

    from app import config as cfg
    importlib.reload(cfg)
    assert cfg.LLM_BASE_URL == EXPECTED_DEFAULTS["LLM_BASE_URL"]
    assert cfg.LLM_API_KEY == EXPECTED_DEFAULTS["LLM_API_KEY"]
    assert cfg.EMBED_MODEL == EXPECTED_DEFAULTS["EMBED_MODEL"]
    assert cfg.EMBED_DIM == EXPECTED_DEFAULTS["EMBED_DIM"]
    assert cfg.EMBED_TIMEOUT == EXPECTED_DEFAULTS["EMBED_TIMEOUT"]
    assert cfg.QDRANT_URL == EXPECTED_DEFAULTS["QDRANT_URL"]
    assert cfg.QDRANT_PORT == EXPECTED_DEFAULTS["QDRANT_PORT"]
    assert cfg.CHUNK_SIZE == EXPECTED_DEFAULTS["CHUNK_SIZE"]
    assert cfg.CHUNK_OVERLAP == EXPECTED_DEFAULTS["CHUNK_OVERLAP"]
    assert list(cfg.DEFAULT_ACL_GROUPS) == EXPECTED_DEFAULTS["DEFAULT_ACL_GROUPS"]
    assert ".txt" in list(cfg.SUPPORTED_EXTENSIONS)
    assert cfg.APP_PORT == EXPECTED_DEFAULTS["APP_PORT"]
    assert cfg.QUERY_DECOMPOSITION_ENABLED is False
    assert cfg.QUERY_DECOMPOSITION_MAX == 3
    assert cfg.GUARD_PASSAGES_ENABLED is True
    assert cfg.GUARD_PASSAGES_MAX_WORKERS == 8
    assert cfg.GUARD_JUDGE_MAX_RETRIES == 0
    assert cfg.GUARD_JUDGE_MAX_INPUT_CHARS == 4000
    assert cfg.GUARD_TIER2_MAX_TOKENS == 512
    assert cfg.EMBED_MAX_KEEPALIVE_CONNECTIONS == 20
    assert cfg.QUERY_MAX_CHARS == 10_000
    assert cfg.SEARCH_MAX_LIMIT == 50


def test_config_openrouter_override(monkeypatch):
    from tests.constants import TEST_OPENROUTER_URL

    monkeypatch.setenv("LLM_BASE_URL", TEST_OPENROUTER_URL)
    monkeypatch.setenv("LLM_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODEL", "meta-llama/llama-3.1-8b-instruct")
    import importlib

    from app import config as cfg
    importlib.reload(cfg)
    assert cfg.LLM_BASE_URL == TEST_OPENROUTER_URL
    assert cfg.LLM_API_KEY == "sk-or-test"
    assert cfg.LLM_MODEL == "meta-llama/llama-3.1-8b-instruct"
