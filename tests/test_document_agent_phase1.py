from __future__ import annotations

import io
import tempfile
from pathlib import Path

import fitz

from src.document_agent import api
from src.document_agent.bm25 import rank_bm25, rank_vectors
from src.document_agent.pdf_ingest import chunk_words, pdf_to_chunks, safe_filename
from src.document_agent.store import LocalStore


def pdf_bytes() -> bytes:
    pdf = fitz.open()
    p = pdf.new_page()
    p.insert_text((72, 72), "Le systeme solaire contient le Soleil, des planetes et des lunes.")
    data = pdf.tobytes()
    pdf.close()
    return data


def test_pdf_source_and_chunks():
    doc_id, chunks = pdf_to_chunks(pdf_bytes(), r"C:\incoming\test.pdf")
    assert len(doc_id) == 64
    assert chunks[0]["page"] == 1
    assert chunks[0]["filename"] == "test.pdf"
    assert "Soleil" in chunks[0]["text"]
    assert safe_filename("../../evil.pdf") == "evil.pdf"
    assert chunk_words("a b c d e f g", 4, 2) == ["a b c d", "c d e f", "e f g"]


def test_local_store_and_retrievers(tmp_path, manifest_factory):
    store = LocalStore(tmp_path / "db.json")
    manifest = manifest_factory()
    d = [
        {"chunk_id": "1", "document_id": "A", "filename": "a.pdf", "page": 1, "chunk_index": 0, "text": "chat noir dort", "embedding": [1.0, 0.0]},
        {"chunk_id": "2", "document_id": "B", "filename": "b.pdf", "page": 3, "chunk_index": 0, "text": "voiture rapide", "embedding": [0.0, 1.0]},
    ]
    store.put_document("A", d[:1], manifest)
    store.put_document("B", d[1:], manifest)
    assert len(store.list_documents()) == 2
    assert rank_bm25("chat", store.all_chunks())[0][0]["chunk_id"] == "1"
    assert rank_vectors([0.0, 1.0], store.dense_chunks(manifest))[0][0]["chunk_id"] == "2"
    store.put_document("A", d[:1], manifest)
    assert len(store.all_chunks()) == 2


def test_api_with_stub_embedder(tmp_path, monkeypatch, manifest_factory, signed_in):
    class StubEmbedder:
        manifest = manifest_factory(128)

        def encode(self, texts):
            return [[1.0] + [0.0] * 127 for _ in texts]
    store = LocalStore(tmp_path / "chunks.json")
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "get_embedder", lambda: StubEmbedder())
    client, _ = signed_in
    bad = client.post("/documents/upload", files={"file": ("fake.txt", b"no", "text/plain")})
    assert bad.status_code == 400
    uploaded = client.post("/documents/upload", files={"file": ("guide.pdf", pdf_bytes(), "application/pdf")})
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["chunks"] >= 1
    assert client.get("/documents").json()["documents"][0]["filename"] == "guide.pdf"
    found = client.post("/search", json={"query": "Soleil", "mode": "bm25"})
    assert found.status_code == 200, found.text
    assert found.json()["results"][0]["page"] == 1
    assert client.post("/search", json={"query": "Soleil", "mode": "vector_local"}).status_code == 200
    assert client.post("/search", json={"query": "Soleil", "mode": "vector_atlas"}).status_code == 400
