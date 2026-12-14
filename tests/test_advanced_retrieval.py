from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import fitz
import pytest
from fastapi.testclient import TestClient

from src.document_agent import api
from src.document_agent.bm25 import BM25Index, LexicalCache, lexical_tokens, rank_bm25
from src.document_agent.hybrid import reciprocal_rank_fusion
from src.document_agent.pdf_ingest import pdf_to_chunks
from src.document_agent.store import LocalStore


def row(doc, text, vector=None):
    return {"chunk_id": f"{doc}:1", "document_id": doc, "filename": f"{doc}.pdf", "page": 1,
            "chunk_index": 0, "text": text, "embedding": vector or [1.0, 0.0]}


def test_cached_parity_bounds_scope_and_metadata():
    chunks = [row("b", "Spark SQL l'étaiement"), row("a", "Spark SQL l'étaiement"),
              row("c", "SparkSession répétition SQL SQL")]
    cache = LexicalCache(max_entries=2)
    cold = cache.index(chunks)
    assert cache.index(chunks) is cold
    for query in ("Spark SQL", "l'étaiement", "inconnu", ""):
        assert cache.search(query, chunks, 20) == rank_bm25(query, chunks, 20)
    scoped = cache.index(chunks, "scope")
    assert scoped is not cold
    renamed = [dict(r, filename="changed") for r in chunks]
    assert cache.search("spark", renamed)[0][0]["filename"] == "changed"
    assert cache.index(chunks, "scope") is scoped
    assert cache.index(chunks, config="L2") is not cold
    assert cache.index(chunks) is not cold
    assert len(cache._entries) <= 2
    uncached = LexicalCache(max_bytes=1)
    assert uncached.index(chunks) is not uncached.index(chunks)
    assert uncached.bytes == 0


def test_cached_replacement_rollback_legacy_and_concurrent_snapshot(tmp_path, manifest_factory):
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps([row("legacy", "legacy text")]), encoding="utf-8")
    store = LocalStore(path)
    manifest = manifest_factory()
    cache = LexicalCache()
    old = store.begin("a")
    store.put_document("a", [row("a", "original")], manifest, pending=old)
    assert cache.search("original", store.all_chunks("a"), scope="a")
    assert cache.search("legacy", store.all_chunks("legacy"), scope="legacy")
    captured = Event()
    activate = Event()

    def in_flight():
        snapshot = store.all_chunks("a")
        captured.set()
        assert activate.wait(10)
        return cache.search("original", snapshot, scope="a")

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(in_flight)
        assert captured.wait(10)
        store.put_document("a", [row("a", "replacement")], manifest)
        assert not cache.search("original", store.all_chunks("a"), scope="a")
        assert cache.search("replacement", store.all_chunks("a"), scope="a")
        activate.set()
        assert future.result()[0][0]["generation_id"] == old.generation_id
    store.rollback("a", old.generation_id, 2, manifest)
    assert cache.search("original", store.all_chunks("a"), scope="a")
    independent = [row("legacy", "different text")]
    assert not cache.search("legacy", independent, scope="legacy")
    assert cache.search("different", independent, scope="legacy")


def test_french_variants_and_technical_terms():
    assert lexical_tokens("", "L4") == []
    assert lexical_tokens("L’étaiement d'excavation s’échauffer qu'est-ce n’est", "L1") == [
        "l’étaiement", "d'excavation", "s’échauffer", "qu'est", "ce", "n’est",
        "étaiement", "excavation", "échauffer", "est", "est",
    ]
    assert lexical_tokens("e\u0301cole dʼinge\u0301nierie", "L2") == ["école", "d'ingénierie"]
    assert lexical_tokens("école à Noël", "L2-accent") == ["ecole", "a", "noel"]
    assert lexical_tokens("Spark SQL SparkSession PySpark MongoDB FastAPI Python 3.11 — OCR", "L4") == [
        "spark", "sql", "sparksession", "pyspark", "mongodb", "fastapi", "python", "3", "11", "ocr"]
    assert lexical_tokens("cheval chevaux", "L4") == ["cheval", "chevaux"]


def rrf(lexical, dense, **changes):
    return reciprocal_rank_fusion(lexical, dense, **(
        dict(lexical_weight=.75, dense_weight=.25, constant=1, lexical_depth=10, dense_depth=10, top_k=10)
        | changes))


def test_rrf_formula_missing_duplicate_depth_ties_and_extremes():
    a, b, c = (row(k, k) for k in ("a", "b", "c"))
    got = rrf([(b, 10), (a, 9), (b, 8)], [(a, .8), (c, .7)])
    assert [r["document_id"] for r, _, _ in got] == ["a", "b", "c"]
    assert got[0][1] == pytest.approx(.75/3 + .25/2)
    assert got[1][2]["lexical"]["rank"] == 1
    assert got[1][2]["dense"] is None
    assert rrf([(b, 10)], [(a, .8)], lexical_weight=.5, dense_weight=.5)[0][0] == a
    assert len(rrf([(b, 10), (a, 9)], [(c, .7)], lexical_depth=1, dense_depth=0)) == 1
    assert [r for r, *_ in rrf([(a, 9)], [(b, .8)], lexical_weight=0, dense_weight=1)] == [b]
    assert [r for r, *_ in rrf([(a, 9)], [(b, .8)], lexical_weight=1, dense_weight=0)] == [a]
    assert len(rrf([(a, 9)], [(dict(a, generation_id="different"), .8)])) == 2
    assert rrf([], []) == []


def test_fusion_evaluation_distinguishes_hit_and_multi_positive_recall():
    from scripts.benchmark_retrieval_phase1a import metrics

    a, b, c = (row(k, k) for k in ("a", "b", "c"))
    output = rrf([(a, 10)], [(b, .8)], top_k=1)
    measured = metrics([[r["chunk_id"] for r, _, _ in output]], [{a["chunk_id"], c["chunk_id"]}])
    assert measured["Recall@5"] == 0.5
    assert measured["Hit@5"] == 1.0


def test_hybrid_api_one_snapshot_provenance_scope_and_fallback(tmp_path, monkeypatch, manifest_factory, signed_in):
    client, owner = signed_in
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps([row("legacy", "mot commun")]), encoding="utf-8")
    root_store = LocalStore(path)
    store = root_store.owned(owner)
    manifest = manifest_factory()
    old = store.begin("a")
    store.put_document("a", [row("a", "mot commun")], manifest, pending=old)
    store.put_document("incompatible", [row("incompatible", "mot commun")],
                       replace(manifest, checkpoint_sha256="c"*64))
    store.put_document("lexical", [row("lexical", "mot commun")],
                       replace(manifest, checkpoint_sha256="c"*64))
    from src.document_agent.store import prepare_rows
    staged = store.begin("a")
    store._stage(staged, prepare_rows(staged, [row("a", "mot staging")], manifest), manifest)
    calls = []

    def encode(_):
        if not calls:
            store.put_document("a", [row("a", "nouveau")], manifest)
        calls.append(True)
        return [[1., 0.]]

    monkeypatch.setattr(api, "get_store", lambda: root_store)
    monkeypatch.setattr(api, "get_embedder", lambda: SimpleNamespace(manifest=manifest, encode=encode))
    with monkeypatch.context():
        response = client.post("/search", json={"query": "mot commun", "mode": "hybrid", "explain": True})
        data = response.json()
        assert response.status_code == 200 and data["mode"] == "hybrid"
        results = {r["document_id"]: r for r in data["results"]}
        assert results["a"]["generation_id"] == old.generation_id
        assert results["a"]["fusion"]["dense"]["rank"] == 1
        assert "legacy" not in results
        assert results["lexical"]["fusion"]["dense"] is None
        assert results["incompatible"]["fusion"]["dense"] is None
        scoped = client.post("/search", json={"query": "mot commun", "mode": "hybrid",
                                               "document_id": "lexical"}).json()
        assert (scoped["mode"], scoped["requested_mode"], scoped["fallback_reason"]) == (
            "bm25", "hybrid", "no_compatible_active_vectors")
        assert [r["document_id"] for r in scoped["results"]] == ["lexical"]

        def fail():
            raise RuntimeError("private detail")

        monkeypatch.setattr(api, "get_embedder", fail)
        unavailable = client.post("/search", json={"query": "mot commun", "mode": "hybrid"}).json()
        assert unavailable["fallback_reason"] == "dense_unavailable"
        assert unavailable["mode"] == "bm25"
        assert "private detail" not in str(unavailable)


def test_synthetic_document_fixture_preserves_page_evidence():
    path = Path(__file__).parent / "fixtures/document_domain_synthetic.json"
    fixture = json.loads(path.read_bytes())
    with fitz.open() as pdf:
        for passage in fixture["source_pages"]:
            pdf.new_page().insert_text((72, 72), passage)
        _, chunks = pdf_to_chunks(pdf.tobytes(), "synthetic.pdf")
    for question in fixture["questions"]:
        assert question["human_review_status"] == "synthetic"
        if question["answerable"]:
            for evidence in question["evidence"]:
                assert evidence["supporting_text"] in chunks[evidence["page"] - 1]["text"]
    assert BM25Index(chunks).search("Spark SQL", chunks)[0][0]["page"] == 1
