"""Strict Pydantic schemas for API input, output, and internal processing.

All models forbid extra fields and validate non-blank strings so malformed
payloads fail fast at the boundary instead of inside services.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app import config


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _non_blank(v: str, name: str) -> str:
    if not v.strip():
        raise ValueError(f"{name} must not be blank")
    return v


def _non_blank_list(v: list[str], name: str) -> list[str]:
    cleaned = [g for g in (g.strip() for g in v) if g]
    if not cleaned:
        raise ValueError(f"{name} must contain at least one group")
    return cleaned


class IngestRequest(StrictModel):
    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=500_000)
    source: str = Field(default="", max_length=500)
    acl_groups: list[str] = Field(default_factory=list)

    @field_validator("title", "text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        return _non_blank(v, "field")

    @field_validator("acl_groups")
    @classmethod
    def _groups_valid(cls, v: list[str]) -> list[str]:
        if not v:
            from app import config
            return list(config.DEFAULT_ACL_GROUPS)
        return _non_blank_list(v, "acl_groups")


class AskRequest(StrictModel):
    question: str = Field(min_length=1, max_length=config.QUERY_MAX_CHARS)
    # Dev only: replace with groups from verified authentication.
    authorized_groups: list[str] | None = None

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, v: str) -> str:
        return _non_blank(v, "question")

    @field_validator("authorized_groups")
    @classmethod
    def _auth_groups_valid(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        return _non_blank_list(v, "authorized_groups")


class SearchParams(StrictModel):
    query: str = Field(min_length=1, max_length=config.QUERY_MAX_CHARS)
    groups: str = ""
    limit: int | None = Field(default=None, ge=1, le=config.SEARCH_MAX_LIMIT)

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, v: str) -> str:
        return _non_blank(v, "query")


class Passage(StrictModel):
    doc_id: str = ""
    title: str = "Unknown"
    source: str = ""
    text: str = ""
    chunk_id: str = ""
    chunk_index: int = 0
    score: float = 0.0


class QueryPlan(StrictModel):
    """Structured output of the query-planner LLM call: the sub-queries plus
    the scope verdict, so one call replaces the separate scope judge."""

    sub_queries: list[str]
    in_scope: bool
    scope_reason: str


class Source(StrictModel):
    doc_id: str = ""
    title: str = "Unknown"
    source: str = ""
    chunk_id: str = ""
    chunk_index: int = 0


class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    qdrant_url: str = ""
    embed_model: str = ""
    collection: str = ""


class IngestResponse(StrictModel):
    doc_id: str
    chunk_count: int = Field(ge=1)


class AskResponse(StrictModel):
    answer: str = Field(min_length=1)
    sources: list[Source] = Field(default_factory=list)


class DeleteResponse(StrictModel):
    deleted: str


class DocumentRecord(StrictModel):
    doc_id: str
    title: str = ""
    source: str = ""
    acl_groups: str = "[]"
    chunk_count: int = 0
    created_at: str = ""
