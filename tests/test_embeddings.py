"""Embedding client tests — llama.cpp OpenAI-compatible /v1/embeddings, mocked HTTP."""

from unittest.mock import MagicMock, patch

from app.clients.embeddings import embed_query, embed_texts
from tests.constants import TEST_EMBED_BASE_URL, TEST_EMBED_DIM, TEST_EMBED_MODEL


def _mock_post(payload_vectors):
    m = MagicMock()
    m.raise_for_status.return_value = None
    m.json.return_value = {
        "data": [{"embedding": v, "index": i} for i, v in enumerate(payload_vectors)]
    }
    return m


def test_embed_texts_posts_openai_compatible_schema():
    vecs = [[0.1] * TEST_EMBED_DIM, [0.2] * TEST_EMBED_DIM]
    with patch("app.clients.embeddings._client.post", return_value=_mock_post(vecs)) as p:
        out = embed_texts(
            ["hello", "world"], base_url=TEST_EMBED_BASE_URL, model=TEST_EMBED_MODEL
        )
        assert out == vecs
        args, kwargs = p.call_args
        assert args[0] == f"{TEST_EMBED_BASE_URL.rstrip('/')}/embeddings"
        body = kwargs["json"]
        assert body["model"] == TEST_EMBED_MODEL
        assert body["input"] == ["hello", "world"]


def test_embed_query_single_string():
    vecs = [[0.3] * TEST_EMBED_DIM]
    with patch("app.clients.embeddings._client.post", return_value=_mock_post(vecs)):
        out = embed_query("hello", base_url=TEST_EMBED_BASE_URL, model="m")
        assert out == vecs[0]
        assert len(out) == TEST_EMBED_DIM
