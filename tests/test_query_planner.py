"""Query planner tests — mocked LLM client, no network."""

from unittest.mock import MagicMock, patch

import pytest

import config
import query_planner
from guardrails_service import GuardViolation


def _client_returning(content):
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return client


def _plan(content, question="q"):
    with patch.object(
        query_planner, "_get_client", return_value=_client_returning(content)
    ):
        return query_planner.plan_queries(question)


@pytest.fixture(autouse=True)
def _max3(monkeypatch):
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_MAX", 3)


def test_simple_question_stays_single():
    assert _plan('{"sub_queries": ["vpn policy"]}', "vpn policy") == ["vpn policy"]


def test_compound_question_split_into_parts():
    out = _plan(
        '{"sub_queries": ["how to deploy the API", "production release approvers"]}'
    )
    assert out == ["how to deploy the API", "production release approvers"]


def test_dedupes_strips_and_caps_at_max():
    out = _plan('{"sub_queries": [" a ", "A", "", "b", "c", "d"]}')
    assert out == ["a", "b", "c"]


def test_max_below_two_skips_llm(monkeypatch):
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_MAX", 1)
    with patch.object(query_planner, "_get_client") as m_client:
        assert query_planner.plan_queries("q") == ["q"]
    m_client.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        "1. first\n2. second",
        '["a", "b"]',
        '{"sub_queries": "a"}',
        '{"sub_queries": ["a"], "extra": 1}',
        "",
    ],
)
def test_malformed_output_falls_back_to_question(bad):
    assert _plan(bad) == ["q"]


def test_empty_plan_falls_back_to_question():
    assert _plan('{"sub_queries": []}') == ["q"]


def test_llm_error_falls_back_to_question():
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("down")
    with patch.object(query_planner, "_get_client", return_value=client):
        assert query_planner.plan_queries("q") == ["q"]


def test_guard_blocked_sub_query_dropped():
    def fake_check(text, label="prompt"):
        if text == "bad":
            raise GuardViolation(MagicMock(reason="x"))

    with patch.object(query_planner, "check_text", side_effect=fake_check):
        assert _plan('{"sub_queries": ["bad", "good"]}') == ["good"]


def test_requests_strict_json_schema():
    client = _client_returning('{"sub_queries": ["v"]}')
    with patch.object(query_planner, "_get_client", return_value=client):
        query_planner.plan_queries("q")
    rf = client.chat.completions.create.call_args.kwargs["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    assert "sub_queries" in rf["json_schema"]["schema"]["properties"]
