"""Agent factory + ask/search API tests — all external calls mocked."""

from unittest.mock import AsyncMock, MagicMock, patch

from tests.constants import TEST_LLM_BASE_URL


def test_chat_client_uses_configured_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    import importlib

    import config as cfg

    importlib.reload(cfg)
    import rag_agent

    importlib.reload(rag_agent)
    with patch.object(rag_agent, "OpenAIChatClient") as m_client:
        rag_agent.get_chat_client()
        _, kwargs = m_client.call_args
        assert kwargs["base_url"] == "https://openrouter.ai/api/v1"
        assert kwargs["api_key"] == "sk-or-test"
        assert kwargs["model"] == "some-model"


def test_ask_endpoint_returns_answer_and_sources(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from fastapi.testclient import TestClient

    import api as api_mod
    from retrieval_service import RetrievalGroup

    with (
        patch.object(api_mod, "answer_question", return_value="Do X. [Deploy]"),
        patch.object(
            api_mod,
            "retrieve_for_question",
            return_value=[
                RetrievalGroup(
                    "How to deploy?",
                    [{"doc_id": "d1", "title": "Deploy", "source": "m.md", "text": "t"}],
                )
            ],
        ),
    ):
        c = TestClient(api_mod.app)
        r = c.post("/ask", json={"question": "How to deploy?"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body.get("answer")
        assert body["sources"][0]["title"] == "Deploy"


def test_answer_question_llamacpp_uses_chat_completions(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "llamacpp")
    import importlib

    import config as cfg

    importlib.reload(cfg)
    import rag_agent

    importlib.reload(rag_agent)
    # _chat_completion() uses the OpenAI SDK (see commit 96414c4), which talks
    # through its own httpx.Client — so patch the SDK constructor, not httpx.post.
    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(message=MagicMock(content="grounded"))
    ]
    with (
        patch.object(rag_agent, "retrieve_for_question", return_value=[]),
        patch.object(rag_agent, "OpenAI") as m_openai,
        patch.object(rag_agent, "create_rag_agent") as m_agent,
    ):
        m_openai.return_value.chat.completions.create.return_value = fake_resp
        import asyncio

        out = asyncio.run(rag_agent.answer_question("q?", ["g"]))
        assert out == "grounded"
        _, kwargs = m_openai.call_args
        assert kwargs["base_url"] == cfg.LLM_BASE_URL
        create_kwargs = (
            m_openai.return_value.chat.completions.create.call_args.kwargs
        )
        assert create_kwargs["model"] == cfg.LLM_MODEL
        m_agent.assert_not_called()


def test_answer_question_openrouter_uses_agent(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    import importlib

    import config as cfg

    importlib.reload(cfg)
    import rag_agent

    importlib.reload(rag_agent)
    fake_agent = MagicMock()
    fake_agent.run = AsyncMock(return_value=MagicMock(text="agent answer"))
    with patch.object(rag_agent, "create_rag_agent", return_value=fake_agent):
        import asyncio

        out = asyncio.run(rag_agent.answer_question("q?", ["g"], groups=[]))
        assert out == "agent answer"


def test_search_endpoint_enforces_groups(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from fastapi.testclient import TestClient

    import api as api_mod

    with patch.object(api_mod, "retrieve_for_question", return_value=[]) as m:
        c = TestClient(api_mod.app)
        r = c.get("/search", params={"query": "x", "groups": "a,b"})
        assert r.status_code == 200
        _, kwargs = m.call_args
        assert kwargs["authorized_groups"] == ["a", "b"]
