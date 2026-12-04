"""Schema tests — strict input/output validation at API boundaries."""

import pytest
from fastapi.testclient import TestClient

from app.schemas import AskRequest, IngestRequest


def test_ingest_rejects_extra_fields():
    with pytest.raises(Exception):
        IngestRequest(title="t", text="x", bogus="nope")


def test_ingest_rejects_blank_and_applies_default_groups():
    with pytest.raises(Exception):
        IngestRequest(title="  ", text="x")
    req = IngestRequest(title="t", text="x", acl_groups=[])
    assert req.acl_groups == ["engineering"] or len(req.acl_groups) >= 1


def test_ask_rejects_blank_question_and_extra():
    with pytest.raises(Exception):
        AskRequest(question="   ")
    with pytest.raises(Exception):
        AskRequest(question="q", injected="x")


def test_search_limit_bounds(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from unittest.mock import patch

    from app import main as api_mod
    c = TestClient(api_mod.app)
    with patch.object(api_mod, "retrieve_for_question", return_value=[]):
        assert c.get("/search", params={"query": "x", "limit": 100}).status_code == 422
        assert c.get("/search", params={"query": "x", "limit": 3}).status_code == 200


def test_ask_response_shape_enforced(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from unittest.mock import patch

    from app import main as api_mod
    from app.services.retrieval import RetrievalGroup

    with (
        patch.object(api_mod, "answer_question", return_value="ans"),
        patch.object(
            api_mod,
            "retrieve_for_question",
            return_value=[
                RetrievalGroup(
                    "q?",
                    [
                        {
                            "doc_id": "d",
                            "title": "T",
                            "source": "s",
                            "text": "t",
                            "chunk_id": "d:0",
                            "chunk_index": 0,
                            "score": 0.5,
                        }
                    ],
                )
            ],
        ),
    ):
        c = TestClient(api_mod.app)
        body = c.post("/ask", json={"question": "q?"}).json()
        assert set(body) == {"answer", "sources"}
        assert set(body["sources"][0]) == {
            "doc_id",
            "title",
            "source",
            "chunk_id",
            "chunk_index",
        }
        assert body["sources"][0]["chunk_id"] == "d:0"
