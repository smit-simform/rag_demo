"""Embedding client for llama.cpp --embedding server (OpenAI-compatible).

Assumes host process, e.g.:
  llama-server -m nomic-embed-text-v1.5.f32.gguf --embedding --pooling_type mean --port 8081
Then EMBED_BASE_URL=http://localhost:8081/v1 (host) or
http://host.docker.internal:8081/v1 (from Docker).
"""

import httpx

from app import config

# One pooled client: reuses keep-alive connections across embedding calls.
_client = httpx.Client(limits=httpx.Limits(max_keepalive_connections=config.EMBED_MAX_KEEPALIVE_CONNECTIONS))


def embed_texts(
    texts: list[str],
    base_url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
) -> list[list[float]]:
    base_url = base_url or config.EMBED_BASE_URL
    model = model or config.EMBED_MODEL
    timeout = timeout if timeout is not None else config.EMBED_TIMEOUT
    base = base_url.rstrip("/")
    resp = _client.post(
        f"{base}/embeddings",
        json={"model": model, "input": texts},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()["data"]
    # ensure order by index
    data = sorted(data, key=lambda d: d.get("index", 0))
    return [d["embedding"] for d in data]


def embed_query(
    query: str,
    base_url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
) -> list[float]:
    return embed_texts([query], base_url=base_url, model=model, timeout=timeout)[0]
