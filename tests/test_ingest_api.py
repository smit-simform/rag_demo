"""Ingest API tests — mocked embed + qdrant + sqlite (no live services needed)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.constants import (
    TEST_COLLECTION,
    TEST_DEFAULT_ACL_GROUPS,
    TEST_EMBED_DIM,
    TEST_QDRANT_URL,
)


def _make_client(tmp_path):
    import os

    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    os.environ["QDRANT_URL"] = TEST_QDRANT_URL
    os.environ["COLLECTION"] = TEST_COLLECTION
    import importlib

    from app import main as api_mod
    from app.services import ingest
    importlib.reload(ingest)
    importlib.reload(api_mod)
    return TestClient(api_mod.app), ingest


def test_health(tmp_path):
    client, _ = _make_client(tmp_path)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_text_happy_path(tmp_path):
    client, _ = _make_client(tmp_path)
    fake_vecs = [[0.1] * TEST_EMBED_DIM, [0.2] * TEST_EMBED_DIM]
    with (
        patch("app.services.ingest.embed_texts", return_value=fake_vecs),
        patch("app.services.ingest.upsert_chunks") as mock_upsert,
        patch("app.services.ingest.register_document") as mock_reg,
    ):
        mock_reg.return_value = "doc-123"
        r = client.post(
            "/ingest",
            json={
                "title": "Deploy",
                "text": "x" * 2500,
                "source": "manual.md",
                "acl_groups": list(TEST_DEFAULT_ACL_GROUPS),
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert "doc_id" in body
        assert body["chunk_count"] == 3
        assert mock_upsert.call_count == 1
        assert mock_reg.call_count == 1


def test_ingest_rejects_empty_text(tmp_path):
    client, _ = _make_client(tmp_path)
    r = client.post("/ingest", json={"title": "t", "text": "   "})
    assert r.status_code == 422


def test_ingest_file_upload(tmp_path):
    client, _ = _make_client(tmp_path)
    fake_vecs = [[0.1] * TEST_EMBED_DIM]
    with (
        patch("app.services.ingest.embed_texts", return_value=fake_vecs),
        patch("app.services.ingest.upsert_chunks"),
        patch("app.services.ingest.register_document", return_value="doc-f"),
    ):
        r = client.post(
            "/ingest/file",
            files={"file": ("note.txt", b"hello world")},
            data={"title": "Note"},
        )
        assert r.status_code == 200, r.text
        assert "doc_id" in r.json()
        assert r.json()["chunk_count"] == 1


def test_list_and_delete_documents(tmp_path):
    client, _ = _make_client(tmp_path)
    with patch("app.main.list_documents", return_value=[{"doc_id": "a", "title": "t"}]):
        r = client.get("/documents")
        assert r.status_code == 200
        assert r.json()[0]["doc_id"] == "a"
    with patch("app.main.delete_document", return_value=True):
        r = client.delete("/documents/a")
        assert r.status_code == 200
