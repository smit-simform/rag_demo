"""Retrieval tests — mocked embed + Qdrant (no live services needed)."""

from unittest.mock import MagicMock, patch

from app.services.query_planner import Plan
from tests.constants import TEST_EMBED_DIM


def _mock_point(payload, score=0.9):
    p = MagicMock()
    p.payload = payload
    p.score = score
    return p


def test_retrieve_enforces_acl_filter():
    from qdrant_client import models

    from app.services import retrieval
    fake_client = MagicMock()
    fake_client.query_points.return_value = MagicMock(
        points=[
            _mock_point(
                {
                    "doc_id": "d1",
                    "title": "T",
                    "source": "s",
                    "acl_groups": ["engineering"],
                    "text": "passage",
                }
            ),
        ]
    )
    with (
        patch.object(
            retrieval, "embed_query", return_value=[0.1] * TEST_EMBED_DIM
        ),
        patch.object(retrieval, "get_qdrant", return_value=fake_client),
    ):
        out = retrieval.retrieve_passages("q", ["engineering", "ml"])
        assert len(out) == 1
        _, kwargs = fake_client.query_points.call_args
        f = kwargs["query_filter"]
        cond = f.must[0]
        assert isinstance(cond, models.FieldCondition)
        assert cond.match.any == ["engineering", "ml"]


def test_retrieve_empty_groups_returns_no_results():
    from app.services import retrieval
    with (
        patch.object(retrieval, "embed_query") as m_embed,
        patch.object(retrieval, "get_qdrant") as m_qdrant,
    ):
        assert retrieval.retrieve_passages("q", []) == []
        m_embed.assert_not_called()
        m_qdrant.assert_not_called()


def test_retrieve_maps_payload_and_score():
    from app.services import retrieval
    fake_client = MagicMock()
    fake_client.query_points.return_value = MagicMock(
        points=[
            _mock_point(
                {
                    "doc_id": "d1",
                    "title": "Deploy",
                    "source": "m.md",
                    "acl_groups": ["engineering"],
                    "text": "step 1",
                    "chunk_id": "d1:0",
                    "chunk_index": 0,
                },
                score=0.77,
            ),
        ]
    )
    with (
        patch.object(
            retrieval, "embed_query", return_value=[0.1] * TEST_EMBED_DIM
        ),
        patch.object(retrieval, "get_qdrant", return_value=fake_client),
    ):
        (hit,) = retrieval.retrieve_passages("q", ["engineering"])
        assert hit["title"] == "Deploy"
        assert hit["text"] == "step 1"
        assert hit["score"] == 0.77
        assert hit["doc_id"] == "d1"


def _payload(chunk_id, text="t"):
    return {
        "doc_id": "d",
        "title": "T",
        "source": "s",
        "chunk_id": chunk_id,
        "text": text,
    }


def _batch(*lists):
    """Fake query_batch_points responses: one list of (chunk_id, score) per query."""
    return [
        MagicMock(points=[_mock_point(_payload(cid), score) for cid, score in hits])
        for hits in lists
    ]


def _decompose(monkeypatch, retrieval, sub_queries, responses, limit):
    from app import config
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_ENABLED", True)
    fake_client = MagicMock()
    fake_client.query_batch_points.return_value = responses
    with (
        patch.object(
            retrieval, "plan_question", return_value=Plan(sub_queries)
        ),
        patch.object(
            retrieval,
            "embed_texts",
            return_value=[[0.1] * TEST_EMBED_DIM] * len(sub_queries),
        ),
        patch.object(retrieval, "get_qdrant", return_value=fake_client),
    ):
        groups = retrieval.retrieve_for_question(
            "q", ["engineering"], limit=limit
        )
    return groups, fake_client


def test_decomposed_batch_request_has_acl_and_threshold_per_query(monkeypatch):
    from app import config
    from app.services import retrieval
    _, fake_client = _decompose(
        monkeypatch,
        retrieval,
        ["q1", "q2"],
        _batch([("a", 0.9)], [("b", 0.8)]),
        limit=4,
    )
    fake_client.query_batch_points.assert_called_once()
    requests = fake_client.query_batch_points.call_args.kwargs["requests"]
    assert len(requests) == 2
    for req in requests:
        cond = req.filter.must[0]
        assert cond.key == config.PAYLOAD_ACL_FIELD
        assert list(cond.match.any) == ["engineering"]
        assert req.score_threshold == config.RETRIEVAL_SCORE_THRESHOLD
        assert req.limit == 4


def test_round_robin_gives_every_sub_query_coverage(monkeypatch):
    from app.services import retrieval
    # q1 has three strong hits, q2 only weaker ones; with limit=2, q2 must
    # still get a slot (a pure score sort would return a1, a2).
    groups, _ = _decompose(
        monkeypatch,
        retrieval,
        ["q1", "q2"],
        _batch([("a1", 0.95), ("a2", 0.9), ("a3", 0.85)], [("b1", 0.5)]),
        limit=2,
    )
    assert [g.query for g in groups] == ["q1", "q2"]
    assert [p["chunk_id"] for p in groups[0].passages] == ["a1"]
    assert [p["chunk_id"] for p in groups[1].passages] == ["b1"]
    assert groups[1].passages[0]["score"] == 0.5  # cosine score kept


def test_round_robin_dedupes_across_groups_and_caps_total(monkeypatch):
    from app.services import retrieval
    groups, _ = _decompose(
        monkeypatch,
        retrieval,
        ["q1", "q2"],
        _batch([("x", 0.9), ("a", 0.8)], [("x", 0.85), ("b", 0.7), ("c", 0.6)]),
        limit=3,
    )
    # x is claimed by q1 first; q2 skips it and takes its next hits.
    assert [p["chunk_id"] for p in groups[0].passages] == ["x", "a"]
    assert [p["chunk_id"] for p in groups[1].passages] == ["b"]
    flat = retrieval.flatten(groups)
    assert [p["chunk_id"] for p in flat] == ["x", "b", "a"]


def test_single_sub_query_delegates_to_retrieve_passages(monkeypatch):
    from app import config
    from app.services import retrieval
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_ENABLED", True)
    with (
        patch.object(retrieval, "plan_question", return_value=Plan(["q"])),
        patch.object(
            retrieval, "retrieve_passages", return_value=[{"chunk_id": "x"}]
        ) as m_single,
    ):
        groups = retrieval.retrieve_for_question("q", ["engineering"])
    assert groups == [retrieval.RetrievalGroup("q", [{"chunk_id": "x"}])]
    m_single.assert_called_once()


def test_decomposition_disabled_skips_planner(monkeypatch):
    from app import config
    from app.services import retrieval
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_ENABLED", False)
    with (
        patch.object(retrieval, "plan_question") as m_plan,
        patch.object(retrieval, "retrieve_passages", return_value=[]),
    ):
        groups = retrieval.retrieve_for_question("q", ["engineering"])
    assert groups == [retrieval.RetrievalGroup("q", [])]
    m_plan.assert_not_called()


def test_provided_queries_skip_planner(monkeypatch):
    from app import config
    from app.services import retrieval
    monkeypatch.setattr(config, "QUERY_DECOMPOSITION_ENABLED", True)
    with (
        patch.object(retrieval, "plan_question") as m_plan,
        patch.object(retrieval, "retrieve_passages", return_value=[]),
    ):
        retrieval.retrieve_for_question("q", ["engineering"], queries=["q"])
    m_plan.assert_not_called()


def test_retrieve_for_question_empty_groups():
    from app.services import retrieval
    assert retrieval.retrieve_for_question("q", []) == []


def test_format_groups_single_and_multiple():
    from app.services.retrieval import RetrievalGroup, format_groups, format_passages

    p = {"title": "T", "source": "s", "text": "body"}
    assert format_groups([RetrievalGroup("q", [p])]) == format_passages([p])
    assert format_groups([]) == format_passages([])
    out = format_groups([RetrievalGroup("q1", [p]), RetrievalGroup("q2", [])])
    assert "### Sub-question: q1\nTitle: T" in out
    assert "### Sub-question: q2\nNo authorized passages found." in out
