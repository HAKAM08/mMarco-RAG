"""Shared publication path for native PDF and OCR ingestion."""
from hashlib import sha256

from .sources import sources_for
from .observability import runtime_metrics

class InvalidDocument(ValueError):
    """The extraction adapter rejected the upload."""

def owned_document_id(owner_id, fingerprint):
    return sha256(f"documind-owner-v1:{owner_id}:{fingerprint}".encode("ascii")).hexdigest()


def index_document(payload, filename, extract, store, load_embedder):
    fingerprint = sha256(payload).hexdigest()
    owner_id = store.owner_id
    document_id = owned_document_id(owner_id, fingerprint) if owner_id else fingerprint
    pending = store.begin(document_id)
    try:
        try:
            with runtime_metrics.operation("document_extract"):
                actual_id, chunks, pages, *extra = extract(payload, filename)
        except ValueError as exc:
            raise InvalidDocument(str(exc)) from exc
        if actual_id != fingerprint:
            raise RuntimeError("Extraction returned a different document identity")
        processing = extra[0] if extra else None
        if processing:
            chunks[0]["processing"] = processing
        with runtime_metrics.operation("document_embed"):
            embedder = load_embedder()
            vectors = embedder.encode([row["text"] for row in chunks])
        if not vectors or len(vectors) != len(chunks):
            raise RuntimeError("Embedding count mismatch")
        for row, vector in zip(chunks, vectors):
            row["embedding"] = vector
            if owner_id:
                row.update(document_id=document_id, content_fingerprint=fingerprint,
                           chunk_id=f"{document_id}:p{row['page']}:c{row['chunk_index']}")
        manifest = embedder.manifest
        if owner_id:
            sources_for(store).retain(pending, payload, chunks[0]["filename"], fingerprint)
    except Exception:
        store.abandon(pending)
        raise
    with runtime_metrics.operation("document_publish"):
        store.put_document(document_id, chunks, manifest, pending=pending)
    return {"document_id": document_id, "filename": chunks[0]["filename"],
            "pages_with_text": pages, "chunks": len(chunks),
            "embedding_dimensions": manifest.dimensions,
            "generation_id": pending.generation_id, "embedding_space_id": manifest.embedding_space_id,
            **({"processing": processing} if processing else {})}
