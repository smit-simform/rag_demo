"""Ingestion service: parse -> chunk -> embed -> Qdrant upsert + SQLite registry."""

import sqlite3
import uuid
from pathlib import Path
from uuid import uuid4

from phoenix.otel import register
from qdrant_client import QdrantClient, models

import config
from chunking import chunk_text
from embeddings import embed_texts

tracer_provider = register(
    project_name="rag_demo",
)


tracer = tracer_provider.get_tracer(__name__)


@tracer.chain
def get_qdrant() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL)


@tracer.chain
def ensure_collection(client: QdrantClient | None = None) -> None:
    client = client or get_qdrant()
    distance = getattr(
        models.Distance, config.QDRANT_DISTANCE.upper(), models.Distance.COSINE
    )
    if not client.collection_exists(config.COLLECTION):
        client.create_collection(
            collection_name=config.COLLECTION,
            vectors_config=models.VectorParams(
                size=config.EMBED_DIM, distance=distance
            ),
        )
    try:
        client.create_payload_index(
            collection_name=config.COLLECTION,
            field_name=config.PAYLOAD_ACL_FIELD,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception as e:  # noqa: BLE001
        print(e)


@tracer.chain
def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


@tracer.chain
def init_db() -> None:
    db_path = Path(config.SQLITE_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS documents(
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT DEFAULT '',
                acl_groups TEXT DEFAULT '',
                chunk_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now'))
            )"""
        )


@tracer.chain
def register_document(
    doc_id: str, title: str, source: str, acl_groups: list[str], chunk_count: int
) -> str:
    import json

    init_db()
    with sqlite3.connect(str(Path(config.SQLITE_PATH))) as con:
        con.execute(
            "INSERT OR REPLACE INTO documents(doc_id,title,source,acl_groups,chunk_count) VALUES(?,?,?,?,?)",
            (doc_id, title, source, json.dumps(acl_groups), chunk_count),
        )
    return doc_id


@tracer.chain
def list_documents() -> list[dict]:
    init_db()
    with sqlite3.connect(str(Path(config.SQLITE_PATH))) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT doc_id,title,source,acl_groups,chunk_count,created_at FROM documents"
        ).fetchall()
        return [dict(r) for r in rows]


@tracer.chain
def delete_document(doc_id: str) -> bool:
    init_db()
    client = get_qdrant()
    ensure_collection(client)
    client.delete(
        collection_name=config.COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key=config.PAYLOAD_DOC_FIELD,
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            )
        ),
    )
    with sqlite3.connect(str(Path(config.SQLITE_PATH))) as con:
        cur = con.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
        return cur.rowcount > 0


@tracer.chain
def upsert_chunks(
    doc_id: str,
    title: str,
    source: str,
    acl_groups: list[str],
    chunks: list[str],
    vectors: list[list[float]],
    client: QdrantClient | None = None,
) -> int:
    client = client or get_qdrant()
    ensure_collection(client)
    points = [
        models.PointStruct(
            id=str(uuid4()),
            vector=vec,
            payload={
                config.PAYLOAD_DOC_FIELD: doc_id,
                "title": title,
                "source": source,
                config.PAYLOAD_ACL_FIELD: acl_groups,
                "chunk_id": f"{doc_id}:{i}",
                "chunk_index": i,
                "text": ch,
            },
        )
        for i, (ch, vec) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(collection_name=config.COLLECTION, points=points)
    return len(points)


@tracer.chain
def ingest_text(
    title: str, text: str, source: str = "", acl_groups: list[str] | None = None
) -> dict:
    if not text or not text.strip():
        raise ValueError("text must not be empty")
    acl_groups = acl_groups or list(config.DEFAULT_ACL_GROUPS)
    doc_id = str(uuid.uuid4())
    chunks = chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)
    vectors = embed_texts(
        chunks, base_url=config.EMBED_BASE_URL, model=config.EMBED_MODEL
    )
    upsert_chunks(doc_id, title, source, acl_groups, chunks, vectors)
    register_document(doc_id, title, source, acl_groups, len(chunks))
    return {"doc_id": doc_id, "chunk_count": len(chunks)}
