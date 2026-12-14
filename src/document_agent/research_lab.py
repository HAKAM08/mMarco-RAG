"""Authenticated, bounded local research surface."""
from functools import lru_cache
from importlib.util import find_spec
from math import log2
import os
from threading import BoundedSemaphore
from time import monotonic, perf_counter
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import Field

from .embedding_sets import compatible_sets
from .observability import runtime_metrics
from .research_artifacts import chart_bytes, experiment_index
from .research_reviews import CollectionCreate, Draft, Form, Freeze, Review, ReviewLedger, effective_case
from .retrieval import SearchRequest, retrieve
from .store import MongoStore

COMPARISON = (
    ("L0", "bm25", "v7-compact"),
    ("L1", "bm25_l1", "v7-compact"),
    ("V3", "vector_local", "v7-compact"),
    ("V7 BiGRU", "research_dense", "v7-bigru"),
    ("V7 compact", "research_dense", "v7-compact"),
    ("L1 + V7 compact", "research_hybrid", "v7-compact"),
    ("Adaptatif compact", "adaptive", "v7-compact"),
)
comparison_slot = BoundedSemaphore(1)


class Compare(Form):
    question: str = Field(min_length=2, max_length=500)
    document_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    depth: int = Field(default=5, ge=1, le=10)
    collection_id: UUID | None = None
    case_id: UUID | None = None


class OcrReview(Form):
    document_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    generation_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    page: int = Field(ge=1, le=150)
    reference: str = Field(min_length=1, max_length=2500)
    independent_reference: bool


def relevance_metrics(ranked, evidence):
    matches = {(e["generation_id"], e["chunk_id"]): e["page"] for e in evidence}
    groups = {e["group"] for e in evidence}
    pages = set(matches.values())
    keys = [(row["generation_id"], row["chunk_id"]) for row, _ in ranked]
    positions = [i for i, key in enumerate(keys[:10], 1) if key in matches]
    ideal = sum(1 / log2(i + 1) for i in range(1, min(10, len(matches)) + 1))
    result = {"MRR@10": 1 / positions[0] if positions else 0,
              "nDCG@10": sum(1 / log2(i + 1) for i in positions) / ideal}
    for depth in (1, 3, 5, 10):
        subset = set(keys[:depth])
        result[f"Recall@{depth}"] = len(subset & matches.keys()) / len(matches)
        result[f"evidence_group_recall@{depth}"] = len({
            e["group"] for e in evidence if (e["generation_id"], e["chunk_id"]) in subset
        }) / len(groups)
        result[f"page_recall@{depth}"] = len({row["page"] for row, _ in ranked[:depth]} & pages) / len(pages)
    return result


def comparison_labels(body, store, generation):
    if not body.collection_id and not body.case_id:
        return None
    collection = next((item for item in ReviewLedger(store).list()
                       if body.collection_id and item["id"] == body.collection_id.hex), None)
    if not collection or collection["split"] != "development" or not body.case_id:
        raise HTTPException(404, {"code": "development_case_unavailable"})
    case = next((item for item in collection["cases"] if item["id"] == body.case_id.hex), None)
    if not case or not case["reviews"] or not case["reviews"][-1]["adjudicated"]:
        raise HTTPException(409, {"code": "adjudicated_development_case_required"})
    effective = effective_case(case)
    evidence = effective["evidence"]
    if (not evidence or effective["question"] != body.question or any(
        anchor["document_id"] != body.document_id or anchor["generation_id"] != generation for anchor in evidence
    )):
        raise HTTPException(409, {"code": "evaluation_scope_mismatch"})
    return evidence


def compare(body, store, get_embedder, registry):
    if not comparison_slot.acquire(blocking=False):
        raise HTTPException(429, {"code": "research_comparison_busy"})
    try:
        with runtime_metrics.operation("comparison"):
            start = perf_counter()
            if not store._document(body.document_id):
                raise HTTPException(404, {"code": "document_not_found"})
            snapshot = store.all_chunks(body.document_id)
            snapshot_ms = (perf_counter() - start) * 1000
            if not snapshot or len(snapshot) > 2000:
                raise HTTPException(422, {"code": "comparison_requires_bounded_document"})
            generation = snapshot[0]["generation_id"]
            labels = comparison_labels(body, store, generation)
            coverage = {name: len(compatible_sets(store, snapshot, name)) for name in ("v7-bigru", "v7-compact")}
            results = []
            for label, mode, model in COMPARISON:
                request = SearchRequest(query=body.question, top_k=10 if labels else body.depth, mode=mode,
                                        model=model, document_id=body.document_id)
                start = perf_counter()
                try:
                    result = retrieve(request, store, get_embedder, registry=registry, snapshot=snapshot,
                                      fixed_l1=label == "L1 + V7 compact")
                except (OSError, ValueError, RuntimeError):
                    results.append({"strategy": label, "requested_mode": mode, "effective_mode": None,
                                    "fallback": "model_unavailable", "passages": []})
                    continue
                ranking = [{"rank": index + 1, "citation_id": f"S{index + 1}",
                            "chunk_id": row["chunk_id"], "generation_id": row["generation_id"],
                            "document_id": row["document_id"], "filename": row["filename"], "page": row["page"],
                            "supporting_excerpt": row["text"][:700], "truncated": len(row["text"]) > 700,
                            "extraction_method": row.get("extraction_method"), "score": score,
                            "branch": result.explanations[index] if index < len(result.explanations) else None}
                           for index, (row, score) in enumerate(result.ranked[:body.depth])]
                results.append({"strategy": label, "requested_mode": mode, "effective_mode": result.effective_mode,
                                "encoder": (result.routing.selected_model if result.routing else
                                            "v3-control" if label == "V3" and ranking else None),
                                "milliseconds": (perf_counter() - start) * 1000,
                                "fallback": result.fallback_reason or ("no_compatible_active_vectors"
                                                                       if label == "V3" and not ranking else None),
                                "passages": ranking, **({"metrics": relevance_metrics(result.ranked, labels)}
                                                        if labels else {})})
            return {"document_id": body.document_id, "generation_id": generation,
                    "snapshot_ms": snapshot_ms, "compatible_chunks": coverage,
                    "total_chunks": len(snapshot), "results": results}
    finally:
        comparison_slot.release()


@lru_cache(maxsize=16)
def service_status(bucket, store, provider):
    from .ocr_ingest import get_indra_converter

    storage = "configured"
    if isinstance(store, MongoStore):
        try:
            import pymongo
            with pymongo.timeout(1):
                store.client.admin.command("ping")
            storage = "healthy"
        except Exception:
            storage = "unavailable"
    try:
        model = provider.health()
    except Exception:
        model = "unknown"
    return {"fastapi": "healthy", "storage": storage,
            "backend": "mongodb" if isinstance(store, MongoStore) else "local",
            "ollama": {"status": "healthy" if model == "available" else
                       "not_configured" if provider.name == "disabled" else
                       "unknown" if model == "unknown" else "unavailable",
                       "model": provider.model},
            "ocr": ("healthy" if get_indra_converter.cache_info().currsize else
                    "unknown" if find_spec("indra_ocr") else "not_configured")}


def research_router(authenticated_user, workspace_store, get_store, get_embedder, registry, get_provider, published_source):
    def require_research(user=Depends(authenticated_user)):
        allowed = {value.strip().replace("-", "").lower() for value in os.getenv("AGENT_RESEARCH_USER_IDS", "").split(",")}
        if os.getenv("AGENT_RESEARCH_ENABLED") != "1" or user.user_id.lower() not in allowed:
            raise HTTPException(403, {"code": "research_access_denied"})

    router = APIRouter(prefix="/laboratory", dependencies=[Depends(require_research)])

    @router.get("/experiments")
    def experiments():
        return experiment_index()

    @router.get("/plots/{identifier}")
    def plot(identifier: str):
        try:
            return Response(chart_bytes(identifier), media_type="image/png")
        except (KeyError, ValueError, OSError):
            raise HTTPException(404, {"code": "research_plot_unavailable"}) from None

    @router.get("/runtime")
    def runtime(provider=Depends(get_provider)):
        try:
            store = get_store()
            status = service_status(int(monotonic() / 15), store, provider)
        except (ValueError, RuntimeError):
            status = {"fastapi": "healthy", "storage": "unavailable", "backend": "unknown",
                      "ollama": {"status": "unknown", "model": provider.model}, "ocr": "unknown"}
        return status | {"models": registry.metadata(), "operations": runtime_metrics.snapshot()}

    @router.post("/compare")
    def compare_document(body: Compare, store=Depends(workspace_store)):
        return compare(body, store, get_embedder, registry)

    @router.get("/collections")
    def list_collections(store=Depends(workspace_store)):
        return ReviewLedger(store).list()

    @router.post("/collections", status_code=201)
    def create_collection(body: CollectionCreate, store=Depends(workspace_store)):
        return ReviewLedger(store).create(body)

    @router.post("/collections/{identifier}/cases", status_code=201)
    def add_case(identifier: UUID, body: Draft, store=Depends(workspace_store)):
        return ReviewLedger(store).add(identifier.hex, body)

    @router.post("/collections/{identifier}/cases/{case_id}/reviews", status_code=201)
    def add_review(identifier: UUID, case_id: UUID, body: Review, store=Depends(workspace_store)):
        return ReviewLedger(store).review(identifier.hex, case_id.hex, body)

    @router.post("/collections/{identifier}/freeze")
    def freeze_collection(identifier: UUID, body: Freeze, store=Depends(workspace_store)):
        return ReviewLedger(store).freeze(identifier.hex, body)

    @router.post("/ocr")
    def evaluate_ocr(body: OcrReview, store=Depends(workspace_store)):
        from .document_intelligence import intelligence_slot, ocr_page
        from .evaluation_metrics import ocr_metrics
        import pymupdf

        if not body.independent_reference:
            raise HTTPException(422, {"code": "independent_transcription_required"})
        meta, data = published_source(store, body.document_id, body.generation_id)
        if meta["mime_type"] != "application/pdf" or body.page > meta["page_count"]:
            raise HTTPException(422, {"code": "pdf_page_required"})
        if not intelligence_slot.acquire(blocking=False):
            raise HTTPException(429, {"code": "document_processing_busy"})
        try:
            with runtime_metrics.operation("ocr_evaluation"), pymupdf.open(stream=data, filetype="pdf") as doc:
                page = doc[body.page - 1]
                if sum(image["width"] * image["height"] for image in page.get_image_info()) > 40_000_000:
                    raise HTTPException(422, {"code": "ocr_source_image_limit"})
                results = []
                for name in ("native", "none", "contrast"):
                    start = perf_counter()
                    try:
                        text = page.get_text("text", sort=True) if name == "native" else ocr_page(page, name, None)
                    except (RuntimeError, ValueError, OSError, ImportError):
                        results.append({"method": name, "status": "unavailable"})
                        continue
                    elapsed = (perf_counter() - start) * 1000
                    if len(text) > 5000:
                        results.append({"method": name, "status": "over_evaluation_limit"})
                        continue
                    results.append({"method": name, "text": text, "status": "measured",
                                    "milliseconds": elapsed, "page_covered": bool(text.strip()),
                                    **ocr_metrics(body.reference, text)})
                if store._generation(body.generation_id).get("processing"):
                    rows = sorted((row for row in store._generation_rows(body.generation_id)
                                   if row["page"] == body.page), key=lambda row: row["chunk_index"])
                    text = "\n".join(row["text"] for row in rows)
                    if len(text) <= 5000:
                        results.append({"method": "advanced_index", "text": text, "status": "measured",
                                        "page_covered": bool(text.strip()), **ocr_metrics(body.reference, text)})
                return {"page": body.page, "normalization": "NFC, casefold and collapsed whitespace",
                        "reference_status": "reviewer_supplied", "results": results}
        finally:
            intelligence_slot.release()

    return router
