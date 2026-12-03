"""Answer + ask/search API tests — all external calls mocked."""

from unittest.mock import MagicMock, patch


def test_ask_endpoint_returns_answer_and_sources(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from fastapi.testclient import TestClient

    from app import main as api_mod
    from app.services.retrieval import RetrievalGroup

    with (
        patch.object(api_mod, "answer_question", return_value="Do X. [Deploy]"),
        patch.object(
            api_mod,
            "retrieve_for_question",
            return_value=[
                RetrievalGroup(
                    "How to deploy?",
                    [
                        {
                            "doc_id": "d1",
                            "title": "Deploy",
                            "source": "m.md",
                            "text": "t",
                            "chunk_id": "d1:2",
                            "chunk_index": 2,
                        }
                    ],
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
        assert body["sources"][0]["chunk_id"] == "d1:2"
        assert body["sources"][0]["chunk_index"] == 2


def test_answer_question_uses_chat_completions(monkeypatch):
    import importlib

    from app import config as cfg
    importlib.reload(cfg)
    from app.services import rag
    importlib.reload(rag)
    # _chat_completion() uses the OpenAI SDK (see commit 96414c4), which talks
    # through its own httpx.Client — so patch the SDK constructor, not httpx.post.
    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(message=MagicMock(content="grounded"))
    ]
    with (
        patch.object(rag, "retrieve_for_question", return_value=[]),
        patch.object(rag, "get_openai_client") as m_openai,
    ):
        m_openai.return_value.chat.completions.create.return_value = fake_resp
        import asyncio

        out = asyncio.run(rag.answer_question("q?", ["g"]))
        assert out == "grounded"
        assert m_openai.call_args.args[0] == cfg.LLM_BASE_URL
        create_kwargs = (
            m_openai.return_value.chat.completions.create.call_args.kwargs
        )
        assert create_kwargs["model"] == cfg.LLM_MODEL


def test_search_endpoint_enforces_groups(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from fastapi.testclient import TestClient

    from app import main as api_mod
    with patch.object(api_mod, "retrieve_for_question", return_value=[]) as m:
        c = TestClient(api_mod.app)
        r = c.get("/search", params={"query": "x", "groups": "a,b"})
        assert r.status_code == 200
        _, kwargs = m.call_args
        assert kwargs["authorized_groups"] == ["a", "b"]


def _ask(monkeypatch, tmp_path, plan, scope_judge=None):
    """POST /ask with the planner, retrieval and answer mocked; returns
    (response, retrieve mock, answer mock, standalone-scope-judge mock)."""
    import os

    from app import config
    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "SCOPE_CHECK_ENABLED", True)
    from fastapi.testclient import TestClient

    from app import main as api_mod
    from app.services.retrieval import RetrievalGroup

    group = RetrievalGroup("q", [])
    with (
        patch.object(api_mod, "check_text"),
        patch.object(api_mod, "make_plan", return_value=plan),
        patch.object(api_mod, "check_scope", scope_judge or MagicMock()) as m_scope,
        patch.object(api_mod, "retrieve_for_question", return_value=[group]) as m_ret,
        patch.object(api_mod, "answer_question", return_value="a") as m_ans,
    ):
        r = TestClient(api_mod.app).post("/ask", json={"question": "q"})
    return r, m_ret, m_ans, m_scope


def test_ask_planner_out_of_scope_returns_422_without_answer(monkeypatch, tmp_path):
    from app.services.query_planner import Plan

    r, _, m_ans, m_scope = _ask(
        monkeypatch, tmp_path, Plan(["q"], "out_of_scope", "joke request")
    )
    assert r.status_code == 422
    assert "joke request" in r.json()["detail"]
    m_ans.assert_not_called()
    m_scope.assert_not_called()


def test_ask_planner_in_scope_skips_standalone_judge(monkeypatch, tmp_path):
    from app.services.query_planner import Plan

    r, m_ret, m_ans, m_scope = _ask(monkeypatch, tmp_path, Plan(["q"], "in_scope"))
    assert r.status_code == 200
    m_scope.assert_not_called()
    assert m_ret.call_args.kwargs["queries"] == ["q"]
    assert m_ans.call_args.kwargs["scope_verified"] is True


def test_ask_without_plan_verdict_runs_standalone_judge(monkeypatch, tmp_path):
    from app.services.query_planner import Plan

    r, _, m_ans, m_scope = _ask(monkeypatch, tmp_path, Plan(["q"]))
    assert r.status_code == 200
    m_scope.assert_called_once_with("q")
    m_ans.assert_called_once()


def test_ask_standalone_judge_out_of_scope_returns_422(monkeypatch, tmp_path):
    from app.guardrails import OutOfScopeViolation
    from app.services.query_planner import Plan

    judge = MagicMock(side_effect=OutOfScopeViolation("general knowledge"))
    r, _, m_ans, _ = _ask(monkeypatch, tmp_path, Plan(["q"]), scope_judge=judge)
    assert r.status_code == 422
    m_ans.assert_not_called()
