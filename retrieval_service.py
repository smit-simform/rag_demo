"""Retrieval: embed query -> Qdrant search with mandatory server-side ACL filter."""

from phoenix.otel import register
from qdrant_client import QdrantClient, models

import config
from embeddings import embed_query
from ingest_service import get_qdrant
from schemas import Passage

tracer_provider = register(
    project_name="rag_demo",
)


tracer = tracer_provider.get_tracer(__name__)


@tracer.chain
def build_acl_filter(authorized_groups: list[str]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key=config.PAYLOAD_ACL_FIELD,
                match=models.MatchAny(any=list(authorized_groups)),
            )
        ]
    )


@tracer.chain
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
            Passage(
                doc_id=str(payload.get(config.PAYLOAD_DOC_FIELD, "")),
                title=str(payload.get("title", "Unknown")),
                source=str(payload.get("source", "")),
                text=str(payload.get("text", "")),
                chunk_id=str(payload.get("chunk_id", "")),
                chunk_index=int(payload.get("chunk_index", 0) or 0),
                score=float(getattr(point, "score", 0.0) or 0.0),
            ).model_dump()
        )
    return hits


@tracer.chain
def format_passages(passages: list[dict]) -> str:
    if not passages:
        return "No authorized passages found."
    return "\n\n".join(
        f"Title: {p['title']}\nSource: {p['source']}\n{p['text']}" for p in passages
    )
