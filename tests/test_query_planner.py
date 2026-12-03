"""Query planner tests — mocked LLM client, no network."""

import json
from unittest.mock import MagicMock, patch

import pytest

from app import config
from app.services import query_planner
from app.guardrails import GuardViolation
from app.services.query_planner import Plan


def _client_returning(content):
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return client


def _out(queries, in_scope=True, reason="ok"):
    return json.dumps(
        {"sub_queries": queries, "in_scope": in_scope, "scope_reason": reason}
    )


def _plan(content, question="q"):
    with patch.object(
        query_planner, "get_openai_client", return_value=_client_returning(content)
    ):
        return query_planner.plan_question(question)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_MAX", 3)
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "SCOPE_CHECK_ENABLED", True)
    # Sub-query guarding is covered separately; keep the ladder out of these tests.
    monkeypatch.setattr(query_planner, "check_text", lambda *a, **k: None)


def test_simple_question_stays_single():
    plan = _plan(_out(["vpn policy"]), "vpn policy")
    assert plan == Plan(["vpn policy"], "in_scope", "ok")


def test_compound_question_split_into_parts():
    plan = _plan(_out(["how to deploy the API", "production release approvers"]))
    assert plan.queries == ["how to deploy the API", "production release approvers"]


def test_dedupes_strips_and_caps_at_max():
    assert _plan(_out([" a ", "A", "", "b", "c", "d"])).queries == ["a", "b", "c"]


def test_out_of_scope_verdict_and_reason():
    plan = _plan(_out(["joke"], in_scope=False, reason="joke request"))
    assert plan.scope == "out_of_scope"
    assert plan.reason == "joke request"


def test_scope_ignored_when_scope_gate_off(monkeypatch):
    monkeypatch.setattr(config, "SCOPE_CHECK_ENABLED", False)
    plan = _plan(_out(["joke"], in_scope=False))
    assert plan.scope is None


def test_max_below_two_without_scope_skips_llm(monkeypatch):
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_MAX", 1)
    monkeypatch.setattr(config, "SCOPE_CHECK_ENABLED", False)
    with patch.object(query_planner, "get_openai_client") as m_client:
        assert query_planner.plan_question("q") == Plan(["q"])
    m_client.assert_not_called()


def test_max_below_two_with_scope_still_classifies(monkeypatch):
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_MAX", 1)
    plan = _plan(_out(["a", "b"]))
    assert plan.queries == ["a"]
    assert plan.scope == "in_scope"


@pytest.mark.parametrize(
    "bad",
    [
        "1. first\n2. second",
        '["a", "b"]',
        '{"sub_queries": "a", "in_scope": true, "scope_reason": ""}',
        '{"sub_queries": ["a"]}',
        '{"sub_queries": ["a"], "in_scope": true, "scope_reason": "", "extra": 1}',
        "",
    ],
)
def test_malformed_output_falls_back_without_scope(bad):
    assert _plan(bad) == Plan(["q"])


def test_empty_plan_falls_back_to_question_keeping_scope():
    plan = _plan(_out([]))
    assert plan.queries == ["q"]
    assert plan.scope == "in_scope"


def test_llm_error_falls_back_without_scope():
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("down")
    with patch.object(query_planner, "get_openai_client", return_value=client):
        assert query_planner.plan_question("q") == Plan(["q"])


def test_guard_blocked_sub_query_dropped(monkeypatch):
    def fake_check(text, label="prompt"):
        if text == "bad":
            raise GuardViolation(MagicMock(reason="x"))

    monkeypatch.setattr(query_planner, "check_text", fake_check)
    assert _plan(_out(["bad", "good"])).queries == ["good"]


def test_requests_strict_json_schema_with_scope_fields():
    client = _client_returning(_out(["v"]))
    with patch.object(query_planner, "get_openai_client", return_value=client):
        query_planner.plan_question("q")
    rf = client.chat.completions.create.call_args.kwargs["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    props = rf["json_schema"]["schema"]["properties"]
    assert {"sub_queries", "in_scope", "scope_reason"} <= set(props)
