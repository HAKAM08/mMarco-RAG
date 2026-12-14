"""Add-on FastAPI routes; run: uvicorn src.document_agent.api_indra:app --reload --port 8001.

Keeps /search, /documents/upload, /health and /answer intact.
"""
from __future__ import annotations

from functools import partial
from typing import Literal

from fastapi import Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from .api import app, get_embedder, upload_error, workspace_store
from .indexing import InvalidDocument, index_document
from .ocr_ingest import extract_ocr_pages, ocr_to_chunks
from .pdf_ingest import MAX_PDF_BYTES
from .document_intelligence import intelligence_slot, intelligent_pdf


async def process_document(operation, *args):
    if not intelligence_slot.acquire(blocking=False):
        raise HTTPException(429, {"code": "document_processing_busy"}, headers={"Retry-After": "5"})
    try:
        return await run_in_threadpool(operation, *args)
    finally:
        intelligence_slot.release()

async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    if not file.filename:
        raise HTTPException(400, "A filename is required")
    payload = await file.read(MAX_PDF_BYTES + 1)
    if len(payload) > MAX_PDF_BYTES:
        raise HTTPException(413, "File exceeds the 12 MB limit")
    return payload, file.filename


@app.post("/ocr/preview", tags=["Indra OCR"])
async def ocr_preview(file: UploadFile = File(...)):
    """Check OCR quality without writing any data to MongoDB."""
    payload, filename = await _read_upload(file)
    try:
        pages = await process_document(extract_ocr_pages, payload, filename)
    except HTTPException:
        raise
    except ValueError as exc:
        raise upload_error("ocr_unavailable", InvalidDocument(str(exc))) from None
    except Exception as exc:
        raise upload_error("ocr_unavailable", exc) from None
    return {"filename": filename, "pages_with_text": len(pages),
            "preview_pages": [{"page": p["page"], "text": p["text"][:2000],
                               "ocr_source": p["ocr_source"]} for p in pages[:5]],
            "notice": "Preview only; no embeddings or MongoDB writes"}


def _index_ocr_file(payload: bytes, filename: str, store):
    result = index_document(payload, filename, ocr_to_chunks, store, get_embedder)
    return {**result, "extraction_method": "indra_ocr"}


@app.post("/documents/upload-ocr", tags=["Indra OCR"])
async def upload_ocr_document(file: UploadFile = File(...), store=Depends(workspace_store)):
    """Index a photo of text or scanned PDF with the existing custom BiGRU."""
    payload, filename = await _read_upload(file)
    try:
        return await process_document(_index_ocr_file, payload, filename, store)
    except HTTPException:
        raise
    except Exception as exc:
        raise upload_error("ocr_indexing_unavailable", exc) from None


@app.post("/documents/upload-intelligent", tags=["Document intelligence"])
async def upload_intelligent_pdf(file: UploadFile = File(...), preset: Literal["none", "contrast"] = "none",
                                 store=Depends(workspace_store)):
    payload, filename = await _read_upload(file)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    try:
        return await process_document(index_document, payload, filename,
                                      partial(intelligent_pdf, preset=preset), store, get_embedder)
    except HTTPException:
        raise
    except Exception as exc:
        raise upload_error("document_intelligence_unavailable", exc) from None
