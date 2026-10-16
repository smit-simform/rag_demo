"""Retrieval: embed query -> Qdrant search with mandatory server-side ACL filter."""

from qdrant_client import QdrantClient, models

import config
from embeddings import embed_query
from ingest_service import get_qdrant


def build_acl_filter(authorized_groups: list[str]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key=config.PAYLOAD_ACL_FIELD,
                match=models.MatchAny(any=list(authorized_groups)),
            )
        ]
    )


def retrieve_passages(
    query: str,
    authorized_groups: list[str],
    limit: int | None = None,
    client: QdrantClient | None = None,
) -> list[dict]:
    """Return top passages visible to authorized_groups. Empty groups -> no results.

    The ACL filter is always applied server-side; it is never disabled.
    """
    if not authorized_groups:
        return []
    vector = embed_query(
        query, base_url=config.EMBED_BASE_URL, model=config.EMBED_MODEL
    )
    client = client or get_qdrant()
    res = client.query_points(
        collection_name=config.COLLECTION,
        query=vector,
        query_filter=build_acl_filter(authorized_groups),
        limit=limit or config.TOP_K,
        with_payload=True,
        score_threshold=0.4,
    )
    hits = []
    for point in res.points:
        payload = point.payload or {}
        hits.append(
            {
                "doc_id": payload.get(config.PAYLOAD_DOC_FIELD, ""),
                "title": payload.get("title", "Unknown"),
                "source": payload.get("source", ""),
                "text": payload.get("text", ""),
                "chunk_id": payload.get("chunk_id", ""),
                "chunk_index": payload.get("chunk_index", 0),
                "score": getattr(point, "score", 0.0),
            }
        )
    return hits


def format_passages(passages: list[dict]) -> str:
    if not passages:
        return "No authorized passages found."
    return "\n\n".join(
        f"Title: {p['title']}\nSource: {p['source']}\n{p['text']}" for p in passages
    )
