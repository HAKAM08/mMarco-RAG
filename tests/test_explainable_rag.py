from hashlib import sha256
from io import BytesIO
from time import perf_counter

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scripts.phase3_fake_provider import FakeProvider
from src.document_agent import api, api_indra
from src.document_agent.answering import AnswerRequest, generate_answer
from src.document_agent.indexing import owned_document_id
from src.document_agent.retrieval import RetrievalResult
from src.document_agent.sources import LocalSources, exact_word_rectangles, sources_for


def run_claims(output, verify=True):
    provider = FakeProvider(output)
    provider.claim_output = True
    rows = [{"document_id": "a", "generation_id": "g", "chunk_id": "c1", "filename": "a.pdf",
             "page": 1, "text": "Le modèle produit 128 dimensions. Le lot contient 16 000 exemples."},
            {"document_id": "b", "generation_id": "h", "chunk_id": "c2", "filename": "b.pdf",
             "page": 1, "text": "Une autre version produit 256 dimensions."}]
    retrieved = RetrievalResult([(row, 1.0) for row in rows], "bm25", "bm25", None, [], 2, 0, 0)
    return generate_answer(AnswerRequest(question="Dimensions ?", verify_support=verify),
                           retrieved, provider, perf_counter())


@pytest.mark.parametrize("output,reason", [
    ('{"claims":[{"text":"Le seuil.","evidence_ids":[]}]}', "invalid_output_schema"),
    ('{"claims":[{"text":"Le seuil.","evidence_ids":["S99"]}]}', "invalid_citations_or_content"),
    ('{"claims":[{"text":"[S1]","evidence_ids":["S1"]}]}', "invalid_citations_or_content"),
    ('{"claims":[{"text":"Le seuil.","evidence_ids":["S1"]}],"conflict":true}', "invalid_citations_or_content"),
])
def test_invalid_claim_output(output, reason):
    result, code = run_claims(output)
    assert (code, result.reason, result.claims, result.citations) == (502, reason, [], [])


def test_claims_preserve_multiple_sources_and_partial_flag():
    result, code = run_claims('{"claims":[{"text":"Deux configurations existent.",'
                              '"evidence_ids":["S1","S2","S1"]}],"partial":true,"conflict":true}', False)
    assert code == 200 and result.partial and result.conflict
    assert result.answer == "Deux configurations existent. [S1] [S2]"
    assert result.claims[0].verification == "source_validated"
    assert result.timings.semantic_verification_ms is None
    assert [ref.generation_id for ref in result.citations] == ["g", "h"]


@pytest.mark.parametrize("text,warning", [
    ("Le modèle produit 256 dimensions.", "quantity_mismatch_warning"),
    ("Le lot contient 20 000 exemples.", "quantity_mismatch_warning"),
    ("La date est le 2026-01-02.", "literal_date_not_found"),
])
def test_literal_warnings_do_not_claim_contradiction(text, warning):
    import json
    result, code = run_claims(json.dumps({"claims": [{"text": text, "evidence_ids": ["S1"]}]}))
    assert code == 200 and result.claims[0].verification == "verification_unavailable"
    assert result.claims[0].findings == [warning]


def test_verifier_removes_altered_exact_quotation_and_keeps_supported_claim():
    result, code = run_claims('{"claims":[{"text":"« produit 258 dimensions »","evidence_ids":["S2"]},'
                              '{"text":"Le modèle produit 128 dimensions.","evidence_ids":["S1"]}]}')
    assert code == 200 and result.partial and result.reason == "claims_removed"
    assert result.answer == "Le modèle produit 128 dimensions. [S1]"
    assert result.claims[0].verification == "support_estimated"
    assert len(result.citations) == 1
    assert result.timings.semantic_verification_ms is not None
    abstained, _ = run_claims('{"claims":[{"text":"« produit 258 dimensions »","evidence_ids":["S2"]}]}')
    assert abstained.status == "insufficient_evidence" and not abstained.citations


def pdf_bytes():
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 50), "Introduction.")
        document.new_page().insert_text((50, 50), "Spark traite les flux.\nLa reprise suit les offsets.")
        return document.tobytes()


@pytest.fixture
def indexed_workspace(signed_in, manifest_factory, monkeypatch):
    client, owner = signed_in

    class Embedder:
        manifest = manifest_factory()

        def encode(self, texts):
            return [[1., 0.] for _ in texts]

    monkeypatch.setattr(api, "get_embedder", Embedder)
    monkeypatch.setattr(api_indra, "get_embedder", Embedder)
    return client, owner, api.get_store().owned(owner)


def upload(client, data, path="/documents/upload", filename="../../source.pdf"):
    return client.post(path, files={"file": (filename, data)})


def source_path(ids):
    return "/documents/{document_id}/generations/{generation_id}/source".format(**ids)


def test_private_pdf_original_preview_and_previous_generation(indexed_workspace):
    client, owner, store = indexed_workspace
    data = pdf_bytes()
    first = upload(client, data)
    assert first.status_code == 200, first.text
    first = first.json()
    assert first["filename"] == "source.pdf"
    original_path = source_path(first)
    assert upload(client, data).json()["generation_id"] != first["generation_id"]
    original = client.get(original_path)
    assert original.content == data and original.headers["content-type"] == "application/pdf"
    assert original.headers["cache-control"] == "no-store"
    metadata = client.get(original_path + "/metadata").json()
    assert metadata["fingerprint"] == sha256(data).hexdigest() and metadata["page_count"] == 2
    assert metadata["generation_id"] == first["generation_id"]
    chunk = store._generation_rows(first["generation_id"])[1]
    highlighted = client.get(original_path + "/pages/2", params={"chunk_id": chunk["chunk_id"]})
    plain = client.get(original_path + "/pages/2")
    assert highlighted.headers["X-Evidence-Highlight"] == "chunk"
    assert highlighted.content != plain.content
    clipped = client.get(original_path + "/pages/2", params={"chunk_id": chunk["chunk_id"], "excerpt_chars": 5})
    assert clipped.headers["X-Evidence-Highlight"] == "chunk"
    assert clipped.content not in {highlighted.content, plain.content}
    assert highlighted.headers["X-Source-Page-Count"] == "2"
    assert client.get(original_path + "/pages/1", params={"chunk_id": chunk["chunk_id"]}).headers[
        "X-Evidence-Highlight"] == "unavailable"
    assert client.get(original_path + "/pages/3").status_code == 404
    assert client.get(original_path, headers={"X-Workspace-User": "previous-epoch"}).status_code == 401
    fs = sources_for(store).directory(owner, first["document_id"], first["generation_id"])
    (fs / "original").write_bytes(b"corrupted")
    assert client.get(original_path).json()["detail"]["code"] == "original_source_unavailable"
    assert client.post("/search", json={"query": "Spark"}).json()["results"]


def test_source_reads_enforce_owner_for_identical_pdf_and_ocr_image(indexed_workspace, monkeypatch):
    a, _, _ = indexed_workspace
    data = pdf_bytes()
    pdf = upload(a, data).json()
    buffer = BytesIO()
    Image.new("RGB", (24, 12), "white").save(buffer, format="PNG")
    image = buffer.getvalue()

    def extract(payload, filename):
        doc = sha256(payload).hexdigest()
        return doc, [{"document_id": doc, "chunk_id": "raw", "filename": filename, "chunk_index": 0,
                      "page": 1, "text": "Texte OCR", "extraction_method": "indra_ocr"}], 1

    monkeypatch.setattr(api_indra, "ocr_to_chunks", extract)
    scan = upload(a, image, "/documents/upload-ocr", "scan.png").json()
    assert a.get(source_path(scan)).content == image
    preview = a.get(source_path(scan) + "/pages/1")
    assert preview.headers["content-type"] == "image/png"
    assert preview.headers["X-Evidence-Highlight"] == "unavailable"
    with TestClient(api.app, base_url="http://localhost",
                    headers={"Origin": "http://localhost:5173"}) as b:
        assert b.get(source_path(scan)).status_code == 401
        b.headers["X-CSRF-Token"] = b.get("/auth/csrf").json()["csrf_token"]
        assert b.post("/auth/register", json={"full_name": "Second User", "email": "other@example.test",
                                             "password": "another test password"}).status_code == 201
        duplicate = upload(b, data).json()
        assert duplicate["document_id"] != pdf["document_id"]
        for ids in (pdf, scan):
            assert b.get(source_path(ids)).status_code == 404
            assert b.get(source_path(ids) + "/pages/1").status_code == 404
            assert b.get(source_path(ids) + "/metadata").status_code == 404
        assert b.get(source_path(duplicate | {"generation_id": pdf["generation_id"]})).status_code == 404
    assert a.post("/auth/logout").status_code == 204
    assert a.get(source_path(scan) + "/pages/1").status_code == 401


def test_staging_and_failed_original_cannot_be_served(indexed_workspace, monkeypatch):
    client, owner, store = indexed_workspace
    data = pdf_bytes()
    valid = upload(client, data).json()
    fingerprint = sha256(data).hexdigest()
    document = owned_document_id(owner, fingerprint)
    pending = store.begin(document)
    sources_for(store).retain(pending, data, "staged.pdf", fingerprint)
    assert client.get(source_path(vars(pending))).status_code == 404
    assert client.get("/documents/not-valid/generations/%2e%2e/source").status_code == 404

    def fail(*_):
        raise OSError("hidden local path")

    monkeypatch.setattr(LocalSources, "retain", fail)
    response = upload(client, data)
    assert response.status_code == 503 and "hidden local path" not in response.text
    assert client.get(source_path(valid)).content == data
    assert store._document(document)["active_generation_id"] == valid["generation_id"]


def test_geometry_fails_closed_for_repeated_and_matches_multiline_text():
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 50), "Flux Spark\nReprise active.\nFlux Spark")
        assert exact_word_rectangles(page, "Flux Spark") == []
        assert len(exact_word_rectangles(page, "Flux Spark Reprise active.")) == 4
        assert not exact_word_rectangles(page, "Flux inexistant")
