"""PFA FastAPI: PDF ingestion, cited chunk retrieval, optional MongoDB Vector Search.

Run: python -m uvicorn src.document_agent.api:app --reload
Try: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter, time
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool

from . import auth
from .conversations import conversation_router
from .answering import AnswerRequest, AnswerResponse, generate_answer
from .indexing import InvalidDocument, index_document
from .llm import DisabledProvider, OllamaProvider, Settings
from .pdf_ingest import MAX_PDF_BYTES, pdf_to_chunks
from .store import ActivationUncertain, LocalStore, MongoStore, StorageConflict
from .sources import SourceUnavailable, render_page, sources_for

from .retrieval import SearchRequest, retrieve
from .retrieval import ResearchModel
from .embedding_sets import (REINDEX_DEADLINE, REINDEX_LIMIT, RESEARCH_MODELS, public_status,
                             reindex_slot, run_reindex, set_key)
from .model_registry import ModelRegistry
from .store import now
from .workspace_records import WorkspaceRecords
from .observability import runtime_metrics
from .research_lab import research_router

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
# Optional, does not overwrite environment variables explicitly set in shell.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


@lru_cache(maxsize=1)
def get_store():
    backend = os.getenv("AGENT_BACKEND", "local").lower()
    if backend == "mongodb":
        return MongoStore(os.getenv("MONGODB_URI", ""),
                          os.getenv("MONGODB_DATABASE", "pfa_agent"),
                          os.getenv("MONGODB_COLLECTION", "chunks"))
    if backend == "local":
        return LocalStore(Path(os.getenv("AGENT_LOCAL_DATA_DIR", ROOT / "data/app")) / "chunks.json")
    raise ValueError("AGENT_BACKEND must be 'local' or 'mongodb'")


@lru_cache(maxsize=1)
def get_embedder():
    from .embedding import CustomEmbedder
    ckpt = os.getenv("AGENT_EMBEDDING_CHECKPOINT", "").strip()
    return CustomEmbedder(ROOT, Path(ckpt) if ckpt else None)


registry = ModelRegistry(ROOT, lambda: get_embedder())


app = FastAPI(title="PFA — Agent de recherche documentaire", version="0.1.0")
app.include_router(auth.router)

PUBLIC_ROUTES = {
    ("GET", "/health"), ("GET", "/auth/csrf"),
    ("POST", "/auth/register"), ("POST", "/auth/login"), ("POST", "/auth/logout"),
}


@app.middleware("http")
async def protect_workspace(request: Request, call_next):
    try:
        if (request.method, request.url.path) not in PUBLIC_ROUTES:
            request.state.workspace_user = await run_in_threadpool(auth.current_user, request)
            expected_owner = request.headers.get("x-workspace-user")
            if expected_owner and expected_owner != request.state.workspace_user.user_id:
                raise auth.error(401, "workspace_session_changed")
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                auth.csrf_check(request)
        path = request.url.path
        stage = {"search": "search", "answer": "answer"}.get(path.lstrip("/"))
        if path in ("/documents/upload", "/documents/upload-ocr", "/documents/upload-intelligent"):
            stage = "upload"
        with runtime_metrics.operation(stage) as metric:
            response = await call_next(request)
            if metric and response.status_code >= 400:
                metric["outcome"] = "busy" if response.status_code == 429 else "failed"
    except HTTPException as exc:
        response = JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def authenticated_user(request: Request) -> auth.PublicUser:
    return request.state.workspace_user


def workspace_store(user: auth.PublicUser = Depends(authenticated_user)):
    try:
        return get_store().owned(user.user_id)
    except Exception as exc:
        raise service_error("storage_unavailable", exc) from None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/system/status")
def system_status():
    return {"status": "ok", "backend": os.getenv("AGENT_BACKEND", "local"),
            "model_checkpoint_exists": (ROOT / "checkpoints" / "v3" / "control_best.pt").is_file()}


@app.get("/documents")
def documents(include_compatibility: bool = False, store=Depends(workspace_store)):
    try:
        rows = store.inventory(get_embedder().manifest) if include_compatibility else store.list_documents()
        return {"documents": rows}
    except Exception as exc:
        raise service_error("document_list_unavailable", exc) from None


def published_source(store, document_id, generation_id):
    try:
        files = sources_for(store)
        files.directory(store.owner_id, document_id, generation_id)
        if not store.reconcile_activation(document_id, generation_id):
            raise SourceUnavailable("Generation not published")
        generation = store._generation(generation_id)
        if generation.get("document_id") != document_id or generation.get("status") != "ready":
            raise SourceUnavailable("Generation unavailable")
        meta, data = files.read(store.owner_id, document_id, generation_id)
        if meta["fingerprint"] != generation.get("content_fingerprint"):
            raise SourceUnavailable("Fingerprint does not match published generation")
        return meta, data
    except SourceUnavailable:
        raise HTTPException(404, {"code": "original_source_unavailable"}) from None
    except Exception as exc:
        raise service_error("source_unavailable", exc) from None


@app.get("/documents/{document_id}/generations/{generation_id}/source")
def original_source(document_id: str, generation_id: str, store=Depends(workspace_store)):
    from urllib.parse import quote
    meta, data = published_source(store, document_id, generation_id)
    return Response(data, media_type=meta["mime_type"], headers={
        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(meta["filename"], safe=""),
        "Content-Security-Policy": "sandbox; default-src 'none'",
        "Cross-Origin-Resource-Policy": "same-origin",
    })


@app.get("/documents/{document_id}/generations/{generation_id}/source/metadata")
def source_metadata(document_id: str, generation_id: str, store=Depends(workspace_store)):
    meta, _ = published_source(store, document_id, generation_id)
    fields = ("filename", "mime_type", "size", "fingerprint", "page_count")
    processing = store._generation(generation_id).get("processing")
    return {"document_id": document_id, "generation_id": generation_id,
            **{key: meta[key] for key in fields}, **({"processing": processing} if processing else {})}


@app.get("/documents/{document_id}/generations/{generation_id}/source/pages/{page}")
def source_page(document_id: str, generation_id: str, page: int,
                chunk_id: str | None = Query(default=None, max_length=160),
                excerpt_chars: int | None = Query(default=None, ge=1, le=32768),
                store=Depends(workspace_store)):
    meta, data = published_source(store, document_id, generation_id)
    evidence = None
    if chunk_id and meta["mime_type"] == "application/pdf":
        evidence = next((row["text"] for row in store._generation_rows(generation_id)
                         if row["chunk_id"] == chunk_id and row["page"] == page
                         and row.get("owner_id") == store.owner_id
                         and row.get("document_id") == document_id
                         and row.get("generation_id") == generation_id
                         and row.get("extraction_method", "pdf_text") == "pdf_text"), None)
    try:
        image, highlighted = render_page(meta, data, page, evidence, excerpt_chars)
    except IndexError:
        raise HTTPException(404, {"code": "source_page_unavailable"}) from None
    except Exception as exc:
        raise service_error("source_preview_unavailable", exc) from None
    return Response(image, media_type="image/png", headers={
        "X-Source-Page-Count": str(meta["page_count"]),
        "X-Evidence-Highlight": "chunk" if highlighted else "unavailable",
        "Cross-Origin-Resource-Policy": "same-origin",
    })


def service_error(code, exc):
    logger.warning("Document agent operation failed operation=%s error=%s", code, type(exc).__name__)
    if isinstance(exc, StorageConflict):
        return HTTPException(409, {"code": "document_revision_conflict"})
    if isinstance(exc, ActivationUncertain):
        return HTTPException(503, {"code": "activation_unconfirmed", "document_id": exc.document_id,
                                   "generation_id": exc.generation_id, "operation_id": exc.operation_id})
    return HTTPException(503, {"code": code})


def upload_error(code, exc):
    if isinstance(exc, InvalidDocument):
        # Only known user-input messages are passed through to the frontend.
        message = str(exc)
        allowed = {
            "No extractable text found. Scanned PDFs need OCR (not included yet).",
            "No readable text found in the image or scanned PDF",
            "File content is not a readable image",
            "Password-protected PDFs are not supported",
            "Not a valid PDF header",
        }
        return HTTPException(400, message if message in allowed else {"code": "invalid_document"})
    return service_error(code, exc)


def _extract_pdf(payload, filename):
    doc_id, chunks = pdf_to_chunks(payload, filename)
    return doc_id, chunks, len({row["page"] for row in chunks})


def _index_pdf(payload, filename, store):
    return index_document(payload, filename, _extract_pdf, store, get_embedder)


@app.post("/documents/upload")
async def upload_pdf(file: UploadFile = File(...), store=Depends(workspace_store)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    # Read bounded bytes to avoid large memory uploads.
    body = await file.read(MAX_PDF_BYTES + 1)
    if len(body) > MAX_PDF_BYTES:
        raise HTTPException(413, "PDF exceeds 12 MB limit")
    try:
        return await run_in_threadpool(_index_pdf, body, file.filename, store)
    except Exception as exc:
        raise upload_error("document_indexing_unavailable", exc) from None


@app.post("/search")
def search(body: SearchRequest, store=Depends(workspace_store)):
    try:
        retrieval = retrieve(body, store, get_embedder, registry=registry)
    except HTTPException:
        raise
    except Exception as exc:
        raise service_error("search_unavailable", exc) from None
    result = {"mode": retrieval.effective_mode, "query": body.query,
            "results": [{"rank": i, "score": round(float(score), 5),
                         "filename": c["filename"], "page": c["page"],
                         "chunk_id": c["chunk_id"], "text": c["text"],
                         "document_id": c["document_id"], "generation_id": c.get("generation_id")}
                        for i, (c, score) in enumerate(retrieval.ranked, start=1)]}
    if retrieval.fallback_reason:
        result.update(requested_mode=body.mode, fallback_reason=retrieval.fallback_reason)
    if retrieval.routing:
        result.update(requested_mode=body.mode, routing=retrieval.routing.model_dump())
    if body.explain:
        for item, explanation in zip(result["results"], retrieval.explanations):
            item["fusion"] = explanation
    return result


@app.get("/retrieval/models")
def retrieval_models():
    return registry.metadata()


@app.get("/retrieval/capabilities")
def retrieval_capabilities():
    return {"default_mode": "bm25", "experimental_modes": ["bm25_l1", "research_dense", "research_hybrid", "adaptive"],
            "max_reindex_chunks": REINDEX_LIMIT}


class ReindexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: ResearchModel


def embedding_target(store, document_id):
    document = store._document(document_id)
    if not document:
        raise HTTPException(404, {"code": "document_not_found"})
    return WorkspaceRecords(store, "embedding_sets"), document["active_generation_id"]


@app.get("/documents/{document_id}/embeddings/status")
def embedding_status(document_id: str, store=Depends(workspace_store)):
    records, generation = embedding_target(store, document_id)
    keys = {model: set_key(document_id, generation, model) for model in RESEARCH_MODELS}
    states = records.get_many(keys.values())
    return {"generation_id": generation, "models": {
        model: public_status(states.get(key) or {"status": "missing"}) for model, key in keys.items()
    }}


@app.post("/documents/{document_id}/embeddings/reindex", status_code=202)
def reindex(document_id: str, body: ReindexRequest, background: BackgroundTasks, store=Depends(workspace_store)):
    from .model_registry import MODELS

    records, generation = embedding_target(store, document_id)
    key = set_key(document_id, generation, body.model)
    current = records.get(key)
    if current and public_status(current)["status"] in ("running", "published"):
        return public_status(current)
    rows = store.all_chunks(document_id, include_embeddings=False)
    if not rows or len(rows) > REINDEX_LIMIT or any(row["generation_id"] != generation for row in rows):
        raise HTTPException(409, {"code": "invalid_reindex_snapshot"})
    if not reindex_slot.acquire(blocking=False):
        raise HTTPException(429, {"code": "reindex_busy"})
    record = {"job_id": uuid4().hex, "document_id": document_id, "generation_id": generation,
              "manifest": MODELS[body.model].manifest.record(), "status": "running",
              "created_at": now(), "updated_at": now(), "completed_chunks": 0, "expected_chunks": len(rows),
              "deadline": time() + REINDEX_DEADLINE}
    try:
        if not records.put(key, record, current["revision"] if current else None):
            raise HTTPException(409, {"code": "reindex_conflict"})
        background.add_task(run_reindex, records, key, rows, registry, body.model, record["job_id"])
    except Exception:
        reindex_slot.release()
        raise
    return public_status(record)


@app.post("/documents/{document_id}/embeddings/cancel")
def cancel_reindex(document_id: str, body: ReindexRequest, store=Depends(workspace_store)):
    records, generation = embedding_target(store, document_id)
    key = set_key(document_id, generation, body.model)
    for _ in range(8):
        current = records.get(key)
        if not current or current["status"] != "running":
            raise HTTPException(409, {"code": "no_active_reindex"})
        cancelled = current | {"status": "cancelled", "updated_at": now()}
        if records.put(key, cancelled, current["revision"]):
            return public_status(cancelled)
    raise HTTPException(409, {"code": "reindex_conflict"})


@lru_cache(maxsize=1)
def get_provider():
    try:
        settings = Settings.from_environment()
        return OllamaProvider(settings) if settings.provider == "ollama" else DisabledProvider(settings)
    except (ValidationError, ValueError):
        return DisabledProvider(Settings(), "provider_configuration_invalid")


@app.get("/llm/health")
def llm_health(provider=Depends(get_provider)):
    status = provider.health()
    return {"status": status, "available": status == "available",
            "provider": provider.name, "model": provider.model}


@app.post("/answer", response_model=AnswerResponse,
          responses={502: {"model": AnswerResponse}, 503: {"model": AnswerResponse},
                     504: {"model": AnswerResponse}})
def answer(body: AnswerRequest, store=Depends(workspace_store), provider=Depends(get_provider)):
    started = perf_counter()
    try:
        retrieval = retrieve(SearchRequest(query=body.question, mode=body.mode, top_k=body.top_k,
                                           document_id=body.document_id, model=body.model),
                             store, get_embedder, skip_empty=True, registry=registry)
        result, code = generate_answer(body, retrieval, provider, started)
    except HTTPException:
        raise
    except Exception as exc:
        raise service_error("answer_unavailable", exc) from None
    return JSONResponse(result.model_dump(mode="json"), status_code=code)


app.include_router(conversation_router(workspace_store, get_embedder, get_provider, registry))
app.include_router(research_router(authenticated_user, workspace_store, get_store, get_embedder, registry,
                                   get_provider, published_source))
