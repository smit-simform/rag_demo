"""Single place that builds OpenAI-SDK clients for every OpenAI-compatible
endpoint (llama.cpp, OpenRouter, ...). Clients are cached per connection."""

import logging
from functools import cache

from openai import OpenAI

logger = logging.getLogger("llm")


@cache
def get_openai_client(base_url: str, api_key: str, timeout: float) -> OpenAI:
    """Cached client for one (base_url, api_key, timeout); a changed setting
    simply yields a new client."""
    logger.info("openai client: base_url=%s timeout=%s", base_url, timeout)
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
