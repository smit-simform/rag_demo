"""Single place that builds OpenAI-SDK clients for every OpenAI-compatible
endpoint (llama.cpp, OpenRouter, ...). Clients are cached per connection."""

import logging
import threading
from contextlib import contextmanager
from functools import cache

from openai import OpenAI

from app import config

logger = logging.getLogger("llm")


@cache
def get_openai_client(
    base_url: str, api_key: str, timeout: float, max_retries: int | None = None
) -> OpenAI:
    """Cached client for one (base_url, api_key, timeout, max_retries); a changed
    setting simply yields a new client. max_retries=None keeps the SDK default (2)."""
    logger.info(
        "openai client: base_url=%s timeout=%s max_retries=%s",
        base_url, timeout, max_retries,
    )
    kwargs = {} if max_retries is None else {"max_retries": max_retries}
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, **kwargs)


@cache
def _slots(base_url: str) -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(config.LLM_MAX_CONCURRENCY)


@contextmanager
def llm_slot(base_url: str):
    """Cap in-flight requests per endpoint. A server that is throughput-bound
    (CPU llama.cpp, free-tier rate limits) answers N concurrent requests N times
    slower, so callers queue HERE, before the client timeout starts, instead of
    burning the timeout while waiting on the server."""
    with _slots(base_url):
        yield
