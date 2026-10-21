"""Retrieval tests — mocked embed + Qdrant (no live services needed)."""

from unittest.mock import MagicMock, patch

from tests.constants import TEST_EMBED_DIM


def _mock_point(payload, score=0.9):
    p = MagicMock()
    p.payload = payload
    p.score = score
    return p


def test_retrieve_enforces_acl_filter():
    from qdrant_client import models

    import retrieval_service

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
            retrieval_service, "embed_query", return_value=[0.1] * TEST_EMBED_DIM
        ),
        patch.object(retrieval_service, "get_qdrant", return_value=fake_client),
    ):
        out = retrieval_service.retrieve_passages("q", ["engineering", "ml"])
        assert len(out) == 1
        _, kwargs = fake_client.query_points.call_args
        f = kwargs["query_filter"]
        cond = f.must[0]
        assert isinstance(cond, models.FieldCondition)
        assert cond.match.any == ["engineering", "ml"]


def test_retrieve_empty_groups_returns_no_results():
    import retrieval_service

    with (
        patch.object(retrieval_service, "embed_query") as m_embed,
        patch.object(retrieval_service, "get_qdrant") as m_qdrant,
    ):
        assert retrieval_service.retrieve_passages("q", []) == []
        m_embed.assert_not_called()
        m_qdrant.assert_not_called()


def test_retrieve_maps_payload_and_score():
    import retrieval_service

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
            retrieval_service, "embed_query", return_value=[0.1] * TEST_EMBED_DIM
        ),
        patch.object(retrieval_service, "get_qdrant", return_value=fake_client),
    ):
        (hit,) = retrieval_service.retrieve_passages("q", ["engineering"])
        assert hit["title"] == "Deploy"
        assert hit["text"] == "step 1"
        assert hit["score"] == 0.77
        assert hit["doc_id"] == "d1"
