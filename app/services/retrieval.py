"""Retrieval: embed query -> Qdrant search with mandatory server-side ACL filter."""

import logging
from dataclasses import dataclass
from itertools import zip_longest

from qdrant_client import QdrantClient, models

from app import config
from app.clients.embeddings import embed_query, embed_texts
from app.services.ingest import get_qdrant
from app.services.query_planner import Plan, plan_question
from app.schemas import Passage
from app.telemetry import tracer

logger = logging.getLogger("retrieval")


@dataclass(frozen=True)
class RetrievalGroup:
    """Passages retrieved for one (sub-)query."""

    query: str
    passages: list[dict]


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
        score_threshold=config.RETRIEVAL_SCORE_THRESHOLD,
    )
    return [_to_passage(point) for point in res.points]


def _to_passage(point) -> dict:
    payload = point.payload or {}
    return Passage(
        doc_id=str(payload.get(config.PAYLOAD_DOC_FIELD, "")),
        title=str(payload.get("title", "Unknown")),
        source=str(payload.get("source", "")),
        text=str(payload.get("text", "")),
        chunk_id=str(payload.get("chunk_id", "")),
        chunk_index=int(payload.get("chunk_index", 0) or 0),
        score=float(getattr(point, "score", 0.0) or 0.0),
    ).model_dump()


def _chunk_key(passage: dict) -> str:
    return passage["chunk_id"] or f"{passage['doc_id']}:{passage['chunk_index']}"


def make_plan(question: str) -> Plan:
    """Plan the question when decomposition is on, else a single-query plan."""
    if config.QUERY_DECOMPOSITION_ENABLED:
        return plan_question(question)
    return Plan([question])


@tracer.chain
def retrieve_for_question(
    question: str,
    authorized_groups: list[str],
    limit: int | None = None,
    client: QdrantClient | None = None,
    queries: list[str] | None = None,
) -> list[RetrievalGroup]:
    """Decompose the question, search each sub-query, merge for coverage.

    `queries` are sub-queries already planned by the caller (so the planner
    call is not repeated); when omitted the question is planned here.

    One sub-query (simple question, decomposition off, or planner failure)
    is exactly retrieve_passages. Otherwise all sub-queries go to Qdrant in
    one batch, each request carrying the ACL filter, and results are picked
    round-robin so every sub-query gets passages, deduped by chunk, capped
    at `limit` in total.
    """
    if not authorized_groups:
        return []
    if queries is None:
        queries = make_plan(question).queries
    if len(queries) < 2:
        return [
            RetrievalGroup(
                question,
                retrieve_passages(
                    question, authorized_groups, limit=limit, client=client
                ),
            )
        ]
    limit = limit or config.TOP_K
    vectors = embed_texts(
        queries, base_url=config.EMBED_BASE_URL, model=config.EMBED_MODEL
    )
    client = client or get_qdrant()
    acl = build_acl_filter(authorized_groups)
    responses = client.query_batch_points(
        collection_name=config.COLLECTION,
        requests=[
            models.QueryRequest(
                query=vector,
                filter=acl,
                limit=limit,
                with_payload=True,
                score_threshold=config.RETRIEVAL_SCORE_THRESHOLD,
            )
            for vector in vectors
        ],
    )
    ranked = [[_to_passage(p) for p in r.points] for r in responses]

    picked: list[list[dict]] = [[] for _ in queries]
    taken: set[str] = set()
    for row in zip_longest(*ranked):
        for i, passage in enumerate(row):
            if len(taken) == limit:
                break
            if passage is None or _chunk_key(passage) in taken:
                continue
            taken.add(_chunk_key(passage))
            picked[i].append(passage)
    groups = [RetrievalGroup(q, p) for q, p in zip(queries, picked, strict=True)]
    logger.info(
        "decomposed retrieval: sub_queries=%d hits_per_query=%s returned=%d",
        len(queries),
        [len(g.passages) for g in groups],
        len(taken),
    )
    return groups


def flatten(groups: list[RetrievalGroup]) -> list[dict]:
    """All passages, interleaved across groups (best hit of each sub-query first)."""
    rows = zip_longest(*(g.passages for g in groups))
    return [p for row in rows for p in row if p is not None]


@tracer.chain
def format_passages(passages: list[dict]) -> str:
    if not passages:
        return "No authorized passages found."
    return "\n\n".join(
        f"Title: {p['title']}\nSource: {p['source']}\n{p['text']}" for p in passages
    )


@tracer.chain
def format_groups(groups: list[RetrievalGroup]) -> str:
    """Evidence for the LLM, grouped under each sub-question when decomposed."""
    if len(groups) <= 1:
        return format_passages(groups[0].passages if groups else [])
    return "\n\n".join(
        f"### Sub-question: {g.query}\n{format_passages(g.passages)}" for g in groups
    )
