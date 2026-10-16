"""FastAPI ingestion service. LLM server stays on host; only Qdrant + app in compose."""

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

import config
from ingest_service import (
    delete_document,
    extract_text,
    ingest_text,
    init_db,
    list_documents,
)
from rag_agent import answer_question
from retrieval_service import retrieve_passages


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title=config.APP_TITLE, lifespan=lifespan)


def _default_acl_groups() -> list[str]:
    return list(config.DEFAULT_ACL_GROUPS)


class IngestRequest(BaseModel):
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = ""
    acl_groups: list[str] = Field(default_factory=_default_acl_groups)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "qdrant_url": config.QDRANT_URL,
        "embed_model": config.EMBED_MODEL,
        "collection": config.COLLECTION,
    }


@app.post("/ingest")
def ingest(req: IngestRequest):
    if not req.text.strip():
        raise HTTPException(422, "text must not be empty")
    try:
        return ingest_text(req.title, req.text, req.source, req.acl_groups)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    acl_groups: str | None = Form(default=None),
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
    import json

    groups = list(config.DEFAULT_ACL_GROUPS)
    if acl_groups:
        try:
            groups = (
                json.loads(acl_groups) if acl_groups.startswith("[") else [acl_groups]
            )
        except Exception:
            groups = [acl_groups]
    return ingest_text(
        title or (file.filename or config.UPLOAD_FALLBACK_FILENAME.replace(".txt", "")),
        text,
        file.filename or config.UPLOAD_FALLBACK_FILENAME,
        groups,
    )


@app.get("/documents")
def get_documents():
    return list_documents()


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    ok = delete_document(doc_id)
    if not ok:
        raise HTTPException(404, "document not found")
    return {"deleted": doc_id}


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    # Dev only: replace with groups from verified authentication.
    authorized_groups: list[str] | None = None


@app.get("/search")
def search(query: str, groups: str | None = None, limit: int | None = None):
    authorized_groups = (
        [g.strip() for g in groups.split(",") if g.strip()]
        if groups
        else list(config.DEFAULT_ACL_GROUPS)
    )
    return retrieve_passages(query, authorized_groups=authorized_groups, limit=limit)


@app.post("/ask")
async def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(422, "question must not be empty")
    # Dev only: replace with groups from verified authentication.
    authorized_groups = req.authorized_groups or list(config.DEFAULT_ACL_GROUPS)
    passages = retrieve_passages(req.question, authorized_groups=authorized_groups)
    try:
        answer = await answer_question(
            req.question, authorized_groups, passages=passages
        )
    except Exception as e:
        raise HTTPException(502, f"LLM request failed: {e}")
    return {
        "answer": answer,
        "sources": [
            {"doc_id": p["doc_id"], "title": p["title"], "source": p["source"]}
            for p in passages
        ],
    }
