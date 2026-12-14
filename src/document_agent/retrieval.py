"""Shared ranking over a single owner-scoped visibility snapshot."""
import logging
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .bm25 import LexicalCache, rank_vectors
from .hybrid import reciprocal_rank_fusion
from .model_registry import MODELS
from .research_routing import DEPTH, LEXICAL_WEIGHT, needs_expansion
from .store import MongoStore

logger = logging.getLogger(__name__)
lexical_cache = LexicalCache()
Mode = Literal["bm25", "vector_local", "vector_atlas", "hybrid", "bm25_l1",
               "research_dense", "research_hybrid", "adaptive"]
ResearchModel = Literal["v7-bigru", "v7-compact", "v6-full"]


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "bm25"
    document_id: str | None = Field(default=None, min_length=1, max_length=128)
    explain: bool = False
    model: ResearchModel = "v7-bigru"


class RoutingMetadata(BaseModel):
    selected_model: ResearchModel | None = None
    reasons: list[str]
    candidate_depth: int
    stages_ms: dict[str, float]


@dataclass
class RetrievalResult:
    ranked: list[tuple[dict, float]]
    requested_mode: Mode
    effective_mode: Mode
    fallback_reason: str | None
    explanations: list[dict]
    searchable_chunks: int
    snapshot_ms: float
    retrieval_ms: float
    routing: RoutingMetadata | None = None


def elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)


def retrieve(body: SearchRequest, store, get_embedder, *, skip_empty=False,
             registry=None, snapshot=None, fixed_l1=False) -> RetrievalResult:
    effective_mode = body.mode
    fallback_reason = None
    explanations = []
    started = perf_counter()
    if body.document_id is not None and not store._document(body.document_id):
        raise HTTPException(404, {"code": "document_not_found"})
    scope = (store.owner_id, body.document_id)
    if body.mode == "vector_atlas" and not isinstance(store, MongoStore):
        raise HTTPException(400, "vector_atlas requires AGENT_BACKEND=mongodb and an Atlas vector index")
    research = body.mode in ("bm25_l1", "research_dense", "research_hybrid", "adaptive")
    if snapshot is None:
        snapshot = store.all_chunks(body.document_id, include_embeddings=not research and body.mode != "bm25")
    snapshot_ms = elapsed_ms(started)
    started = perf_counter()
    if research:
        return retrieve_research(body, store, registry, snapshot, scope, snapshot_ms, started, fixed_l1=fixed_l1)
    if skip_empty and not snapshot:
        return RetrievalResult([], body.mode, effective_mode, None, [], 0, snapshot_ms, elapsed_ms(started))
    if body.mode == "bm25":
        ranked = lexical_cache.search(body.query, snapshot,
                                      body.top_k, scope)
    elif body.mode == "hybrid":
        depth = 20
        lexical = lexical_cache.search(body.query, snapshot, depth, scope)
        try:
            embedder = get_embedder()
            vector = embedder.encode([body.query])[0]
            manifest = embedder.manifest
            manifest.validate(vector)
            compatible = store.compatible_snapshot(snapshot, manifest)
            dense = rank_vectors(vector, compatible, depth)
            fallback_reason = None if dense else "no_compatible_active_vectors"
        except Exception as exc:
            logger.warning("Hybrid dense branch unavailable error=%s", type(exc).__name__)
            fallback_reason = "dense_unavailable"
        if fallback_reason:
            effective_mode = "bm25"
            ranked = lexical[:body.top_k]
        else:
            fused = reciprocal_rank_fusion(
                lexical, dense, lexical_weight=0.95, dense_weight=0.05, constant=10,
                lexical_depth=depth, dense_depth=depth, top_k=body.top_k,
            )
            ranked = [(row, score) for row, score, _ in fused]
            explanations = [parts | {"fusion_score": score} for _, score, parts in fused]
    else:
        embedder = get_embedder()
        vector = embedder.encode([body.query])[0]
        manifest = embedder.manifest
        manifest.validate(vector)
        if body.mode == "vector_local":
            ranked = rank_vectors(vector, store.compatible_snapshot(snapshot, manifest), body.top_k)
        else:
            ranked, effective_mode, fallback_reason = store.atlas_vector_search(
                vector, body.top_k, os.getenv("MONGODB_VECTOR_INDEX", "pfa_vectors_v1"),
                manifest, body.document_id, snapshot=snapshot)
    return RetrievalResult(ranked, body.mode, effective_mode, fallback_reason, explanations,
                           len(snapshot), snapshot_ms, elapsed_ms(started))


def retrieve_research(body, store, registry, snapshot, scope, snapshot_ms, started, *, fixed_l1=False):
    from .embedding_sets import compatible_sets

    t = perf_counter()
    config = "L1" if body.mode == "bm25_l1" or fixed_l1 else "L0"
    lexical = lexical_cache.index(snapshot, scope, config).search(body.query, snapshot, DEPTH)
    stages = {config: elapsed_ms(t)}
    expand, reason = needs_expansion(body.query, lexical) if body.mode == "adaptive" else (True, "explicit_mode")
    selected, fallback, parts = None, None, []
    effective = "bm25_l1" if config == "L1" else "bm25"
    ranked = lexical
    if body.mode != "bm25_l1" and expand:
        t = perf_counter()
        try:
            compatible = compatible_sets(store, snapshot, body.model)
            if not compatible:
                fallback = "no_compatible_active_vectors"
            elif registry is None:
                fallback = "dense_unavailable"
            else:
                vector = registry.encode(body.model, [body.query])[0]
                MODELS[body.model].manifest.validate(vector)
                dense = rank_vectors(vector, compatible, DEPTH)
                selected = body.model
                if body.mode == "research_dense":
                    ranked, effective = dense, "research_dense"
                else:
                    weight = .85 if fixed_l1 else LEXICAL_WEIGHT
                    fused = reciprocal_rank_fusion(
                        lexical, dense, lexical_weight=weight, dense_weight=1-weight,
                        constant=10, lexical_depth=DEPTH, dense_depth=DEPTH, top_k=body.top_k,
                    )
                    ranked = [(row, score) for row, score, _ in fused]
                    parts = [detail | {"fusion_score": score} for _, score, detail in fused]
                    effective = "research_hybrid"
        except Exception as exc:
            logger.warning("Research dense branch unavailable error=%s", type(exc).__name__)
            fallback = "dense_unavailable"
        stages["dense_attempt"] = elapsed_ms(t)
    return RetrievalResult(
        ranked[:body.top_k], body.mode, effective, fallback, parts, len(snapshot),
        snapshot_ms, elapsed_ms(started), RoutingMetadata(
            selected_model=selected, reasons=[reason], candidate_depth=DEPTH, stages_ms=stages,
        ),
    )

