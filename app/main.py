"""FastAPI ingestion + retrieval service. LLM server stays on host; only Qdrant + app in compose."""

import asyncio
import json
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

from app import config
from app.guardrails import (
    GuardViolation,
    OutOfScopeViolation,
    check_scope,
    check_text,
)
from app.services.ingest import (
    delete_document,
    extract_text,
    ingest_text,
    init_db,
    list_documents,
)
from app.services.query_planner import Plan
from app.services.rag import answer_question
from app.services.retrieval import flatten, make_plan, retrieve_for_question
from app.schemas import (
    AskRequest,
    AskResponse,
    DeleteResponse,
    DocumentRecord,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    Passage,
    SearchParams,
    Source,
)
from app.telemetry import tracer


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title=config.APP_TITLE, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
@tracer.chain
def health():
    return HealthResponse(
        status="ok",
        qdrant_url=config.QDRANT_URL,
        embed_model=config.EMBED_MODEL,
        collection=config.COLLECTION,
    )


@app.post("/ingest", response_model=IngestResponse)
@tracer.chain
def ingest(req: IngestRequest):
    try:
        result = ingest_text(req.title, req.text, req.source, req.acl_groups)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return IngestResponse(**result)


@app.post("/ingest/file", response_model=IngestResponse)
@tracer.chain
async def ingest_file(
    file: UploadFile = File(...),
    title: Annotated[str | None, Form()] = None,
    acl_groups: Annotated[str | None, Form()] = None,
):
    suffix = Path(file.filename or config.UPLOAD_FALLBACK_FILENAME).suffix.lower()
    allowed = {
        e.lower() if e.startswith(".") else f".{e.lower()}"
        for e in config.SUPPORTED_EXTENSIONS
    }
    if suffix not in allowed:
        raise HTTPException(422, f"supported: {','.join(sorted(allowed))}")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        text = extract_text(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    if not text.strip():
        raise HTTPException(422, "no extractable text")

    groups = list(config.DEFAULT_ACL_GROUPS)
    if acl_groups:
        try:
            groups = (
                json.loads(acl_groups) if acl_groups.startswith("[") else [acl_groups]
            )
        except Exception:
            groups = [acl_groups]
    req = IngestRequest(
        title=title or (file.filename or config.UPLOAD_FALLBACK_FILENAME),
        text=text,
        source=file.filename or config.UPLOAD_FALLBACK_FILENAME,
        acl_groups=groups,
    )
    try:
        result = ingest_text(req.title, req.text, req.source, req.acl_groups)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return IngestResponse(**result)


@app.get("/documents", response_model=list[DocumentRecord])
@tracer.chain
def get_documents():
    return [DocumentRecord(**d) for d in list_documents()]


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
@tracer.chain
def remove_document(doc_id: str):
    ok = delete_document(doc_id)
    if not ok:
        raise HTTPException(404, "document not found")
    return DeleteResponse(deleted=doc_id)


@app.get("/search", response_model=list[Passage])
@tracer.chain
def search(
    query: Annotated[str, Query(min_length=1, max_length=config.QUERY_MAX_CHARS)],
    groups: Annotated[str, Query()] = "",
    limit: Annotated[int | None, Query(ge=1, le=config.SEARCH_MAX_LIMIT)] = None,
):
    params = SearchParams(query=query, groups=groups, limit=limit)
    authorized_groups = (
        [g.strip() for g in params.groups.split(",") if g.strip()]
        if params.groups
        else list(config.DEFAULT_ACL_GROUPS)
    )
    hits = flatten(
        retrieve_for_question(
            params.query, authorized_groups=authorized_groups, limit=params.limit
        )
    )
    return [Passage(**h) for h in hits]


async def _scope_gate(question: str, plan: Plan) -> None:
    """Enforce the scope gate: the planner's verdict when it has one, else the
    standalone judge. Raises OutOfScopeViolation."""
    if not (config.GUARDRAILS_ENABLED and config.SCOPE_CHECK_ENABLED):
        return
    if plan.scope == "out_of_scope":
        raise OutOfScopeViolation(plan.reason or "no reason given")
    if plan.scope is None:
        await asyncio.to_thread(check_scope, question)


@app.post("/ask", response_model=AskResponse)
@tracer.chain
async def ask(req: AskRequest):
    # Dev only: replace with groups from verified authentication.
    authorized_groups = req.authorized_groups or list(config.DEFAULT_ACL_GROUPS)
    # Fail fast BEFORE retrieval/LLM: run the prompt-injection ladder on the
    # question at the edge. answer_question() re-checks as the authoritative
    # boundary for non-API callers unless told the question was already checked.
    try:
        await asyncio.to_thread(check_text, req.question, label="question")
    except GuardViolation as e:
        raise HTTPException(403, f"blocked by guardrails: {e.verdict.reason}")
    # Planning also classifies scope (one LLM call). Without a planner verdict
    # the standalone scope judge runs in a thread, overlapping retrieval.
    plan = await asyncio.to_thread(make_plan, req.question)
    try:
        _, groups = await asyncio.gather(
            _scope_gate(req.question, plan),
            asyncio.to_thread(
                retrieve_for_question,
                req.question,
                authorized_groups=authorized_groups,
                queries=plan.queries,
            ),
        )
    except OutOfScopeViolation as e:
        raise HTTPException(422, str(e))
    try:
        answer = await answer_question(
            req.question,
            authorized_groups,
            groups=groups,
            scope_verified=True,
            question_checked=True,
        )
    except GuardViolation as e:
        # Raised by check_passages() (poisoned chunk) or the question re-check.
        raise HTTPException(403, f"blocked by guardrails: {e.verdict.reason}")
    except OutOfScopeViolation as e:
        # UX refusal (scope gate), deliberately distinct from injection 403s.
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(502, f"LLM request failed: {e}")
    return AskResponse(
        answer=answer,
        sources=[
            Source(
                doc_id=p["doc_id"],
                title=p["title"],
                source=p["source"],
                chunk_id=p["chunk_id"],
                chunk_index=p["chunk_index"],
            )
            for p in flatten(groups)
        ],
    )
